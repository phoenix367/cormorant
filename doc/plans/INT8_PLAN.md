# INT8_PLAN — an 8-bit configuration of Cormorant

Goal: the next version of Cormorant gets an 8-bit configuration: 8-bit weights and
8-bit arithmetic in kernels of their own, with the models fine-tuned for it.
This document is the investigation that picks the quantization scheme (§0–§6) and
the development plan that follows from it (§7).

**Status (2026-11-22):** phase 0 (the study) done.  The scheme is chosen (§0, §6):
- int8 weights with one power-of-two exponent per output channel;
- int8 activations with a power-of-two exponent per block of 32 values, set at run
  time by the kernel that writes the tensor.

Screened on SmolLM2-135M / 360M, ResNet-18 and MobileNet v2, with a fine-tuning
trial on 135M.  The open decisions are in §8.

Scripts (scratch, not in git; they become study scripts in phase 1, §7):
`/mnt/data/cormorant_repro/tmp/claude_scratch/int8/` —
- `llm_screen.py`: fake quantization of a SmolLM2 checkpoint in torch, every scheme
  of §3.2;
- `cnn_screen.py`: the same for torchvision's ResNet-18 and MobileNet v2, BN folded;
- `qat.py`: the fine-tuning trial (§4).

## 0. Summary

| question | answer |
|---|---|
| can the 8-bit kernels sit beside the int16 ones? | no.  BRAM is 142 / 144, URAM 58 / 64, CLBs 98 % (§1).  The 8-bit kernels go into a bitstream of their own and replace the int16 kernels there; production stays int16 |
| weights | **int8, symmetric [−127, 127], one power-of-two exponent per output channel.** A single exponent per tensor is unusable: SmolLM2-135M ppl 18.16 → 74.8, MobileNet v2 78.8 → 72.8 %.  Per channel costs +0.26 % ppl, and the CNNs stay within 0.2 points.  Real-valued scales gain nothing measurable (§3) |
| activations | **int8 with a power-of-two exponent per block of 32 values along the reduction axis.** The kernel that writes the tensor sets each block's exponent from the block maximum, as a 3-bit shift below a calibrated per-tensor exponent.  With no training: SmolLM2-135M +0.5 % ppl and 360M +0.7 %.  One static exponent per tensor gives +9.9 % on 135M and collapses 360M (ppl 2747); one exponent per token gives +3.8 %.  CNNs at float: ResNet-18 78.2 %, MobileNet v2 78.7 % (float 78.2 / 78.8) |
| attention, KV cache | K, V and q at 8 bits with static per-head exponents; P at 8 bits in blocks of 32 keys (a static 2^−8 grid costs +7 %).  **The complete 8-bit configuration costs +1.2 % ppl on 135M and on 360M before any fine-tuning**, against +0.1 % for int16 |
| what stays wider | the residual stream (int32 on the row-ops unit), the norms, the softmax arithmetic, the accumulators |
| fine-tuning | a polish, not a requirement, for the chosen scheme.  600 distillation steps (23 min on the 4 GB GTX 1050) take its 135M linears from +0.6 to +0.3 %.  The same steps leave the static scheme at +5.3 %.  The complete configuration ends at +0.8 to +1.2 %, with its LM head frozen for lack of GPU memory (§4) |
| why not real-valued scales (TFLite) | no accuracy gain at 8 bits in any screen here or in the literature after fine-tuning, while every kernel output would need a 32-bit multiplier and the bias / residual paths a rescale |
| why not FP8 / MXFP8 | worse than int8 at equal bits on CNNs, more logic per MAC, and no DSP48E2 packing (§2) |
| hardware gain | two int8 MACs per DSP48E2 (§5.1): the MAC grids double at the same DSP count, and every weight and activation byte halves.  LLM decode ≈ +50 % tokens/s, every weight pool halves (§5.4) |

## 1. Constraints

**Area.**  The production bitstream `b4e63457057a` uses 845 / 1248 DSP, 87.0 k /
117.1 k LUT (74 %), 142 / 144 BRAM tiles, 58 / 64 URAM and 98 % of the CLBs
(`facts.yaml` `hw.utilization`).  A second set of five kernels does not fit
beside the first, and neither does any enlarged copy of one of them.  So "separate
kernels" means:
- an 8-bit kernel set in a bitstream of its own (an 8-bit hardware configuration,
  `platforms/kv260_i8.json`);
- the int16 bitstream and its libraries unchanged.

The int8 kernels halve every on-chip buffer counted in elements (weight cache, line
buffers, FIFOs, A panel).  That frees the block RAM and UltraRAM that their wider
accumulators need (§5.3).

**Today's numerics** (doc/ARCHITECTURE.md §5.1–5.2, `inference-scheduler/src/numeric.py`):
- every DMA tensor is int16 with a power-of-two exponent (Q8.8 or per tensor / per
  channel);
- the kernels multiply raw int16, sum in a wrapping int32 and write
  `sat16(floor(acc / 2^8))`;
- a constant weight is encoded at the rank-1 exponent `f_w = f_out + 8 − f_in`, so
  every rescale is a shift;
- the transformer residual is int32 at 2^−15 on the row-ops unit.

The 8-bit scheme should keep the shift-only requantization and the scheduler's
exponent bookkeeping.

**What limits each workload today:**

| workload | limit | what 8 bits change |
|---|---|---|
| LLM decode (SmolLM2-135M 49–51 ms/token, 360M 132 ms) | weight bandwidth: MatmulKernel's GEMV reads 16 int16 weights a cycle through two ports, about 34 of the 50 ms on 135M | 32 weights per cycle on the same ports |
| CNNs, prefill, ViT encoders | ConvKernel's MAC grid (512 MAC/cycle) | 1024 MAC/cycle on the same 512 DSPs (§5.1) |
| depthwise CNNs, stereo | ConvKernel's x path (DEPTHWISE_PLAN) | half the bytes per pixel |
| CMA | the chat server swaps models: 299 + 758 + 495 + 216 + 186 + 54 MiB of pools against `cma=1400M` | weights at half size |

**Fine-tuning resources:**
- a GTX 1050 with 4 GB.  Pascal (sm_61): CUDA 13 dropped it, but torch 2.14.0+cu126
  runs on it at 1.37 TFLOPS fp32, from a scratch venv
  (`/mnt/data/cormorant_repro/tmp/claude_scratch/int8/.venv-cuda`; the repository's
  `.venv-export` is unchanged);
- 8 CPU cores and 46 GB of RAM;
- no ImageNet, COCO or SQuAD training sets locally.  Fine-tuning is therefore
  distillation from the float model on unlabeled inputs: text, images, audio.

## 2. Candidate schemes (literature)

A survey of the primary sources (list at the end):

| scheme | 8-bit accuracy, as published | hardware on the KV260 |
|---|---|---|
| per-tensor weights and activations, power-of-two scales (Xilinx DPU, TQT [14], AMD Quark VINT8 [36]) | PTQ collapses depthwise CNNs: TQT's MobileNet v1 / v2 drop to 0.6 / 0.3 %.  About 2 epochs of retraining recover float or better: TQT MobileNet v2 71.8 % against float 70.1, ResNet-50 75.4 against 75.2 | shift-only requantization; the simplest |
| per-channel weights, per-tensor activations, real-valued scales with an integer multiplier and a shift (gemmlowp / TFLite [10][11]) | PTQ MobileNet v2 69.8 against 71.9; QAT 71.1 (Krishnamoorthi [12]).  Nagel [13]: per-channel brings no significant gain at W8A8 | one multiplier per output lane; residual adds need a rescale |
| per-token dynamic activations (ZeroQuant [20]) | GPT-3-350M Wikitext-2: 21.5 float, 26.2 static PTQ, 21.7 per token | a row maximum before every linear |
| SmoothQuant [19] | LLaMA-7B 11.51 → 11.56 at W8A8 | free: folded into the norms and weights |
| MXINT8 (32 values share an 8-bit power-of-two scale [16]) | direct cast, no calibration: ResNet-18 70.80 against 70.79, MobileNet v2 71.61 against 72.14, LLaMA-7B ppl 9.504 against 9.488 | a shift per block in the accumulation |
| FP8 E4M3 / MXFP8 [16][17] | below int8 on CNNs after QAT: ResNet-18 69.35 against 70.43, MobileNet v2 70.89 against 71.82 | 53–183 % more gates per MAC than int8; no DSP packing |
| W8A16 weight-only | lossless at 8 bits on LLMs [28] | halves weight bytes, but one MAC per DSP |

On the FPGA, one DSP48E2 does two int8 MACs when the two products share an
operand (WP486 [1][2]).  That packing is what doubles the MAC grids (§5.1).

## 3. Accuracy without fine-tuning

### 3.1 Method

**LLMs (`llm_screen.py`)** — the deployed protocol:
- **Position 0.** `<|im_start|>` is position 0, and its K / V come from a float run
  (the sink); positions 1… run the quantized model.
- **Data.** 12 windows of 1023 tokens of the WikiText-2 held-out text
  (`heldout_wikitext2_test.txt`); calibration on the 6 windows of
  `calib_wikitext2_valid.txt`.
- **Metrics.** ppl, and top-1 agreement with float.
- **What is quantized.** q / k / v / o / gate / up / down weights and inputs;
  options for the LM head, the KV cache, q and P.  Norms, residual and SiLU stay
  float.
- **Calibration.** Weights round half away from zero, saturate, and take the
  candidate scale with the lowest error (MSE).  Static activation scales are MSE-best
  over 7–16 candidates on the calibration windows.

For reference, today's int16 policy `pow2+sink+p12` is +0.1 % ppl and 0.969 top-1
on its own held-out set (CHAT_PLAN §10.2).

**CNNs (`cnn_screen.py`):**
- torchvision ResNet-18 / MobileNet v2 (IMAGENET1K_V1), BN folded;
- top-1 over all 1000 classes on Imagenette's 3925 validation images (10 ImageNet
  classes);
- calibration on 260 training images;
- every Conv / Linear input quantized.

Rules: `pt` = one exponent per tensor, `pc` = per output channel, `p2` =
power-of-two, `f` = real-valued, `mx<N>` = a power-of-two exponent per block of
N values along the reduction axis, `bmx<N>w<W>` = the same within W steps below a
calibrated per-tensor exponent (the hardware's form, §5.2), `tok` = per token.

### 3.2 SmolLM2-135M (float ppl 18.156)

| weights | activations (linear inputs) | other | ppl | Δ | top-1 vs float |
|---|---|---|---:|---:|---:|
| pt-p2 | float | | 74.752 | +312 % | 0.453 |
| pc-p2 | float | | 18.203 | +0.26 % | 0.957 |
| pc-f / pc-f MSE-clipped / mx32 | float | | 18.19 | +0.2 % | 0.971–0.973 |
| pc-p2 | float | LM head 8-bit | 18.284 | +0.71 % | 0.941 |
| pc-p2 | pt-p2 static | | 19.948 | +9.87 % | 0.818 |
| pc-f | pt-f static | | 19.709 | +8.55 % | 0.828 |
| pc-f | pt-f static, down_proj input 16-bit | | 18.701 | +3.00 % | 0.895 |
| pc-f | pt-f static + SmoothQuant α 0.5 in the norms | | 19.388 | +6.78 % | 0.852 |
| pc-f | same, down_proj input 16-bit | | 18.432 | +1.52 % | 0.931 |
| pc-f / pc-p2 | per token, real / power-of-two | | 18.612 / 18.845 | +2.5 / +3.8 % | 0.907 / 0.872 |
| pc-p2 | **mx16 / mx32 / mx64** | | **18.249 / 18.264 / 18.290** | **+0.5 / +0.6 / +0.7 %** | 0.948 / 0.946 / 0.936 |
| mx32 | mx32 | | 18.217 | +0.33 % | 0.953 |
| mx32 | mx32 | K, V 8-bit (static per head) | 18.248 | +0.51 % | 0.950 |
| mx32 | mx32 | K, V, q 8-bit | 18.286 | +0.71 % | 0.947 |
| pc-p2 | mx32 | K, V, q, LM head 8-bit | 18.372 | +1.19 % | 0.925 |
| pc-p2 | pt-p2 static | K, V, q 8-bit | 20.060 | +10.5 % | 0.818 |

(The first SmoothQuant runs that also folded into v_proj / up_proj were void: the
float sink's V row came from the unfolded model.  Fixed; the rerun is in §3.3.)

Findings:
- Per-channel weights are necessary and sufficient for the weights.
- With 8-bit activations, one static exponent per tensor costs ~10 % ppl.  The
  outlier channels of the down_proj input and the norm outputs set the range for
  everyone.
- Exponents per block of 32 confine an outlier to its own block: +0.6 % with no
  training and no smoothing.  The block size matters little (16 → 64: +0.5 → +0.7 %).
- The KV cache and q go to 8 bits with static per-head exponents almost free.

### 3.3 The hardware's form, P, SmoothQuant, SmolLM2-360M

SmolLM2-135M (float 18.156):

| weights | activations | other | ppl | Δ | top-1 |
|---|---|---|---:|---:|---:|
| pc-p2 | pt-p2 static + SmoothQuant α 0.5 (all four folds) | | 19.023 | +4.77 % | 0.875 |
| pc-p2 | same, down_proj input 16-bit | | 18.417 | +1.44 % | 0.917 |
| pc-p2 | **bmx32w8** (3-bit block shifts) | | **18.252** | **+0.53 %** | 0.943 |
| pc-p2 | bmx32w16 (4-bit) | | 18.273 | +0.64 % | 0.944 |
| pc-p2 | bmx32w8, o_proj input static | | 18.291 | +0.74 % | 0.940 |
| pc-p2 | bmx32w8 | K, V, q, LM head 8-bit; P 2^−12 (16-bit) | 18.373 | +1.19 % | 0.925 |
| pc-p2 | bmx32w8 | same, P uint8 at 2^−8 | 19.427 | +7.00 % | 0.860 |
| pc-p2 | bmx32w8 | same, P in blocks of 32 keys | 18.390 | +1.29 % | 0.924 |
| pc-p2 | bmx32w8 | same, P in blocks of 16 keys, unsigned | 18.374 | +1.20 % | 0.921 |
| pc-p2 | **bmx32w8, o_proj input static** | **K, V, q, LM head 8-bit; P blocks of 32 keys** | **18.376** | **+1.21 %** | **0.922** |

SmolLM2-360M (float 13.798):

| weights | activations | other | ppl | Δ | top-1 |
|---|---|---|---:|---:|---:|
| pc-p2 | float | | 13.870 | +0.52 % | 0.968 |
| pc-p2 | float | LM head 8-bit | 13.926 | +0.92 % | 0.944 |
| pc-p2 | **pt-p2 static** | | **2747** | collapse | 0.104 |
| pc-f | pt-f static + SmoothQuant in the norms, down_proj input 16-bit | | 14.041 | +1.76 % | 0.937 |
| pc-p2 | mx32 / bmx32w8 | | 13.891 / 13.893 | +0.67 / +0.69 % | 0.956 |
| pc-p2 | bmx32w8 | K, V, q, LM head 8-bit; P 2^−12 | 13.963 | +1.19 % | 0.929 |
| pc-p2 | **bmx32w8** | **K, V, q, LM head 8-bit; P blocks of 32 keys** | **13.971** | **+1.25 %** | **0.927** |

Findings:
- **The hardware's form loses nothing.**  Block exponents bounded to 3-bit shifts below a
  calibrated per-tensor exponent are as good as unbounded MX blocks (18.252 against
  18.264), and 4-bit shifts gain nothing.
- **A static exponent per tensor is not an option for LLMs.**  On 360M one static
  exponent per tensor collapses (ppl 2747).  The 360M model's activation outliers are
  larger, and static per tensor is not even a fine-tuning starting point there.
- **SmoothQuant is not enough on its own.**  Fixed, it brings static 135M from +9.9
  to +4.8 %, and to +1.4 % only with the down_proj input kept at 16 bits.  That would
  mean a 16 × 8 datapath beside the 8 × 8 one.
- **P needs block exponents.**  At 8 bits it costs +7 % on a static 2^−8 grid.  In
  blocks of 32 keys (the reduction axis of P·V) it costs nothing.
- **The o_proj input can stay static** (+0.04): ConvKernel's P·V need not produce
  block exponents.
- **The complete 8-bit configuration costs +1.2 % ppl on both sizes with no training:**
  every linear's weights and inputs, K, V, q, P and the LM head.  For comparison,
  int16 costs +0.1 %.

### 3.4 CNNs (Imagenette, 1000-way top-1)

| weights | activations | ResNet-18 (float 78.17) | MobileNet v2 (float 78.80) |
|---|---|---:|---:|
| pt-p2 | float | 77.50 | 72.84 |
| pc-p2 | float | 78.06 | 78.60 |
| pc-f | float | 78.78 | 78.42 |
| pt-p2 | pt-p2, unsigned after ReLU (the DPU's scheme) | 77.43 | 72.28 |
| pc-p2 | pt-p2, unsigned after ReLU | 78.19 | 78.62 |
| pc-p2 | pt-p2, signed only | 77.76 | 76.92 |
| pc-f | pt-f, unsigned after ReLU (TFLite-like, symmetric) | 78.75 | 78.14 |
| pc-p2 | **mx32 over channels, signed** | **78.17** | **78.70** |

Findings:
- MobileNet v2 needs per-channel weights, as the literature says.
- A static exponent per tensor is then fine for CNNs if post-ReLU tensors use the
  unsigned range.  Signed-only costs MobileNet v2 1.7 points.
- Block exponents recover that bit with signed elements.
- Power-of-two scales lose nothing against real-valued ones.

### 3.5 Attention operands

- K, V (the KV cache) and q at 8 bits with static per-head power-of-two exponents:
  +0.03 / +0.07 ppl (§3.2).  The KV cache halves, and so do the decode attention's
  bytes.
- P (the softmax output) is 2^−12 in today's datapath.  At 8 bits: §3.3.

## 4. Fine-tuning trial

| SmolLM2-135M, 600 steps (615 k tokens, 23 min) | step 0 | 150 | 300 | 450 | 600 |
|---|---:|---:|---:|---:|---:|
| pc-p2 weights, pt-p2 static inputs | 20.017 | 19.515 | 19.394 | 19.092 | **19.121 (+5.3 %)** |
| pc-p2 weights, mx32 inputs | 18.264 | 18.233 | 18.193 | 18.217 | **18.214 (+0.3 %)** |
| the complete 8-bit configuration of §3.3 (LM head frozen at its calibration, q / k / v per-head steps learned, P straight through) | 18.437 | 18.367 | 18.307 | 18.341 | **18.370 (+1.2 %)** |

(ppl on the 12 held-out windows; top-1 agreement 0.817 → 0.851, 0.945 → 0.949 and
0.915 → 0.927.)

**The complete configuration.**
- Its step 0 is worse than §3.3's 18.376 because `qat.py` sets the q / k / v steps
  from the calibration maximum, not by MSE.
- Fine-tuning moves it to 18.31–18.37 (+0.8 to +1.2 %).
- The LM head is frozen: its weight-sized gradients do not fit in 4 GB.
- 600 steps of distillation therefore buy about what a better calibration does.
- Phase 1 has to show whether a longer run with the head trained (teacher logits on
  disk, §8) closes the remaining +1 %.  It is within the ≤ +1.5 % gate either way.

Findings:
- **Static scales.**  Fine-tuning halves the static scheme's loss, but after 600 steps
  it is still ten times the block scheme's untrained loss, and on 360M there is nothing
  to start from (§3.3).
- **Block scheme.**  Fine-tuning takes the remaining 0.6 % down to 0.3 %.

So fine-tuning is a polish step for the block scheme, not a requirement.

`qat.py` fine-tunes SmolLM2-135M by distillation:
- **Student.** Every linear fake-quantized: int8 weights with a learnable log2 step
  per output channel, inputs static per tensor (learnable log2 step) or mx32.  With
  `--p2` the steps round to powers of two (straight-through).
- **Loss.** KL(float ‖ student) over positions ≥ 1.
- **Data.** Random 256-token windows of WikiText-2 train, 4 per step; AdamW, lr
  2e-5 cosine, the steps at 2e-3.
- **Initialization.** The PTQ calibration.
- **Memory.** A custom autograd function recomputes the fake-quantized weight in the
  backward pass rather than storing it, so student, teacher and Adam fit in 4 GB.
- **Speed.** 2.2 s a step on the GTX 1050 (17 s on the CPU).

## 5. Hardware

### 5.1 Two int8 MACs per DSP48E2

The DSP48E2 multiplies 27 × 18 bits.  Two int8 weights of two output channels
share one activation x:

    A:D = w0 · 2^19 + w1        (27 bits; the packed word is a constant, stored packed)
    B   = x                     (int8, sign-extended)
    P  += (w0 · 2^19 + w1) · x  =  S0 · 2^19 + S1

- **The low field.** Weights in [−127, 127] keep every product within ±16 256, so
  16 products sum to |S1| ≤ 260 096 < 2^18.  The low field of 19 bits holds S1 for
  a whole 16-deep cascade, exactly ConvKernel's chain length.
- **Extraction.** `S1 = sext(P[18:0])`, `S0 = (P − S1) >> 19`: exact, one adder per
  field at the chain's end.
- **The weight range.** With −128 allowed, `A:D` could overflow 27 bits and the
  16-term bound would fail.  So weights are symmetric, which costs nothing (§3).
- **Comparison with WP486 [2].** WP486 spaces the fields 18 bits apart, allows
  −128, and gets 7 terms.
- **Unsigned activations** (post-ReLU) are stored as signed with a fixed offset:
  `x_s = x_u − 128`, a flip of the sign bit.
  - The constant `128 · Σ_k w[k][j]` folds into the output channel's bias.
  - Padding takes the value −128.
  - So the full 8 bits survive and the chains stay 16 deep; uint8 × int8 would allow
    only 8.
  - With block exponents (§3.4) this is optional.

Effect:
- ConvKernel: 2 pixels × 32 output channels × 16 input channels = 1024 MAC/cycle on
  its 512 DSPs.
- MatmulKernel's GEMM: 256 MAC/cycle on its 128.

**The DSP's own accumulation.**  ConvKernel's DSP 15 accumulates over the window
positions in P today.  Packed, it cannot, because the low field would overflow.
The chain's output is split every instant, and the two sums are accumulated in the
fabric or the accumulator RAM.

### 5.2 Block exponents in the datapath

A blocked int8 tensor carries:
- one calibrated per-tensor exponent E, as today;
- per block of 32 values along the reduction axis (channels of a pixel for convs,
  features of a row for linears), a 3-bit shift `δ ∈ [0, 7]`.

The block's elements are at `2^(E − δ)`.

**The producer** (ConvKernel's drain, the row-ops unit's NORM / MULACT / COPY,
MatmulKernel's drain):
1. take the block's maximum from the accumulators;
2. set δ from its leading zeros;
3. round and saturate every element at `E − δ`;
4. write the δ bytes beside the block (1 / 32 more bytes, 0.25 bit per element).

**The consumer** (ConvKernel, MatmulKernel):
- shift each 16-term block sum by its δ before accumulating;
- the shift sits where §5.1 already splits the packed fields, so its cost is a
  3-level barrel shift on ~20 bits per field;
- with E bounded and δ ≤ 7, the accumulator needs ~20 + 7 + log2(K / 16) bits,
  within 40.

Static tensors are blocked tensors with δ = 0.  CNN tensors read by VectorOP
(residual adds) or PoolingKernel can stay static per tensor (§3.4), and those
kernels then only align two per-tensor exponents by a shift.

### 5.3 Per kernel

| kernel | int8 change | area notes |
|---|---|---|
| ConvKernel | packed MAC grid (2 px × 32 oc × 16 ic); split + δ shift + 2 × 32 accumulators in fabric per pixel pair; weight cache and line buffer hold twice the elements at the same width; drain: block max → δ, int8 out, bias with the zero-point fold | accumulator buffers carry 64 sums per instant instead of 32: +8–16 URAM at 24–32 bits, paid by the halved weight cache / line buffers; or a first step at 512 MAC/cycle on 256 DSPs (bandwidth gains only) |
| MatmulKernel | GEMV 32 MAC per beat pair (int8 B), GEMM 256 MAC/cycle packed; drain → δ | the A panel halves |
| VectorOPKernel | 16 lanes of int8 per beat; operand pre-shifts for per-tensor exponents; activation / softmax units read int8, softmax P out per §3.3 | tables unchanged |
| PoolingKernel | 16 int8 lanes per beat | — |
| RowOpsKernel | int32 residual and norms unchanged; int8 / blocked outputs (NORM, MULACT, COPY), int8 inputs | small |

### 5.4 Projected gains

These are estimates from the limits of §1, not measurements.  Phase 2 prices them
with the cost models.

| workload | today | int8 estimate |
|---|---|---|
| SmolLM2-135M decode | 20.4 tok/s (49 ms; ~34 ms GEMV) | ~30 tok/s (GEMV ~17 ms) |
| SmolLM2-360M decode | 7.8 tok/s (132 ms; ~90 ms GEMV) | ~11.5 tok/s |
| chat pools (135M / 360M / SmolVLM) | 299 / 758 / 495 MiB | roughly half: all chat models resident in `cma=1400M` at once |
| ResNet-18 | 20.0 ms (grid-bound) | ~11–12 ms with the 1024 MAC/cycle grid |
| depthwise CNNs, stereo, prefill, ViT | x-path / grid-bound | 1.3–1.8× |

## 6. The choice: int8 with power-of-two blocks

1. **Weights.**
   - int8, symmetric [−127, 127], one power-of-two exponent per output channel; the
     kernel's output shift is per channel.
   - This replaces the rank-1 rule's coupling `f_w = f_out + 8 − f_in`, which at 8
     bits would let the activations' exponents dictate the weights' grid.
   - Calibration: the MSE-best of three candidate exponents.
2. **Activations read by ConvKernel / MatmulKernel.**
   - int8 elements, a calibrated per-tensor exponent E (as today's formats), and per
     block of 32 values along the reduction axis a 3-bit shift δ ∈ [0, 7] (§5.2).
   - Elements are at `2^(E − δ)`.
   - The writer of the tensor sets δ from the block's maximum and rounds to nearest,
     ties to even.
   - A tensor may be static (δ = 0 throughout).  That covers the KV cache, q, and the
     CNN tensors that VectorOP / PoolingKernel also read.
   - The o_proj input is blocked: ConvKernel's P·V writes it as blocks.  A static o
     input cost 0.2 points on 12 windows (§9.4).
3. **Attention.**
   - K, V (the KV cache) and q: int8, static per head.
   - P: int8 in blocks of 32 keys, δ set by the softmax unit.
4. **Unsigned (post-ReLU) static tensors.**  Stored with an offset of −128.  The bias
   absorbs `128 · Σ w`, and padding takes −128 (§5.1).
5. **Arithmetic.**
   - Two MACs per DSP48E2 (symmetric weights, 19-bit fields, 16-term chains).
   - Exact block sums, shifted by δ and accumulated in ≥ 40 bits.
   - Outputs: a shift, round to nearest-even and saturate.  int8 for the next MatMul /
     Conv; int16 / int32 where a row op or the residual reads them.
6. **Unchanged.**  The int32 residual stream, RMSNorm / LayerNorm, the softmax's
   arithmetic, RoPE, SiLU / GELU tables (int8 in, int8 or int16 out), and the host
   ops.
7. **Fine-tuning.**
   - Calibration first (PTQ).
   - Then, where a model's yardstick needs it, distillation from the float model:
     learnable power-of-two steps, straight-through rounding, unlabeled inputs, `qat.py`
     generalized.
   - On the GTX 1050 this covers models up to ~135M parameters.  Larger ones (360M,
     SmolVLM, Moonshine base) need teacher logits precomputed to disk or block-wise
     distillation (§8; 360M done with the teacher's top 64 on disk and AdamW in host
     RAM, §9.9).

Against the alternatives:
- **Static per-tensor power-of-two (Xilinx DPU).**  Simplest hardware, but it collapses
  360M and leaves 135M at +5.3 % after fine-tuning.
- **Real-valued scales (TFLite).**  No measurable gain anywhere here, and a multiplier
  per output lane.
- **Per-token scales.**  Worse than blocks (+3.8 %) and needs a row maximum before
  every linear.
- **W8A16.**  Halves the weight bytes but keeps one MAC per DSP, and needs a 16 × 8
  datapath.
- **FP8.**  More logic, no packing, worse on CNNs.

The block scheme costs the hardware two things:
- a 3-bit shift where §5.1 already splits the packed fields;
- a block-maximum unit in the writers that need one: the row-ops unit, the softmax
  unit and ConvKernel's drain (the P·V output, §9.4); MatmulKernel's drain if a model
  needs it.

## 7. Development plan

| phase | content | gate |
|---|---|---|
| 0 study | this document | the scheme chosen (§6) |
| 1 numerics | `inference-scheduler/src/int8_spec.py` — the integer specification (block format, δ selection, packed products, accumulation, rounding); the study scripts' `i8` policies emulating it bit for bit (`llm_study.py`, `vlm_study.py`, `bert_study.py`, `asr_study.py`, the Piper / stereo / YOLO / V-JEPA 2 / SmolVLA studies); formats JSONs with per-channel weight exponents and block flags; the distillation tool (`qat.py` → a study script); a screen of every shipped model | each model within its yardstick: LLM ppl ≤ +1.5 %, CNN top-1 / mAP within 0.5 point, WER, log-mel, EPE, EM / F1 as their plans define |
| 2 kernels | separate 8-bit kernels with their C++ reference models and Verilator benches — MatmulKernel first (the GEMV: decode), then ConvKernel (packed grid, δ shift, fabric accumulators, block-max drain), VectorOP / Pool (16 int8 lanes, exponent pre-shifts), the row-ops unit's and the softmax unit's int8 / blocked outputs; OOC synthesis at 300 MHz | bit-exact with the spec; area within the 8-bit build's budget |
| 3 scheduler | an int8 `DataType`, the `axi.numeric` extensions (per-channel output shifts, block flags, the −128 offset), weight encoding and packing, the simulator and `host_emu` software kernels bit-exact with the spec, the cost models | every library generated for the 8-bit platform, bit-exact on `host_emu` |
| 4 bitstream | `platforms/kv260_i8.json`, the 8-bit block design (a hw project of its own), timing at 250 MHz, the performance model, the board gates | every library bit-exact on the board; the §5.4 projections measured |
| 5 models | calibrate, then fine-tune where needed, every shipped model; the chat server runs the 8-bit bundle | quality gates of phase 1 on the board |

## 8. Open decisions and risks

**Decisions for the maintainer** (1, 2 and MatmulKernel's datapath decided on
2026-11-24, §10):
1. **One 8-bit bitstream replacing the int16 kernels** (recommended), against a
   bitstream swap per workload.  **Decided: one 8-bit bitstream**; so the 8-bit kernels
   also carry the 16-bit modes some layers need (the W8A16 LM head, int16 outputs for
   the row ops, 16-bit first convs).
   - A library is built for one configuration.
   - The chat server would load the 8-bit bundle, since all its models fit in CMA at
     once at 8 bits.
2. **ConvKernel's grid in the 8-bit build.**
   - 1024 MAC/cycle on the 512 DSPs needs 2× accumulator throughput: +8–16 URAM,
     paid by the halved weight cache.
   - Alternatively, a first step at 512 MAC/cycle on 256 DSPs: the bandwidth gains
     only, and room left for the δ logic.
   - **Decided: 512 MAC/cycle first** (today's grid shape with int8 operands and block
     shifts); packing may follow as a second step.
3. **Where the 8-bit block design lives.**  A hw project of its own beside
   `hw/cormorant_hw_128` (a submodule change).
4. **Fine-tuning larger models** (360M, SmolVLM, Moonshine base).  The 4 GB GPU holds
   135M with Adam.  Beyond that:
   - teacher logits precomputed to disk;
   - block-wise distillation (EfficientQAT [27]);
   - or the CPU at ~17 s per 1 k tokens.

   360M took the first route plus AdamW's state in host RAM and half the layers'
   gradients a step (§9.9: 3.1 GiB peak, 4.6 h for 1000 steps, +0.72 %).

**Not screened in phase 0** (screened in phase 1, §9.7, except Gemma 3):
- BERT-base: the literature finds its FFN residual sensitive, but here the residual
  stays int32;
- Moonshine, Piper (log-mel / audio quality), LightStereo-S (a regression output),
  YOLOv5n (mAP), the SigLIP / V-JEPA 2 ViTs, SmolVLA, Gemma 3.

**Not measured yet:** the numbers of §5.4 are estimates.  Phase 2 prices them with
the cost models.

## 9. Phase 1 log

### 9.1 The integer specification (2026-11-23)

`inference-scheduler/src/int8_spec.py` (test: `test/test_int8_spec.py`, 22 cases
against exact arithmetic) fixes the details §6 left open:
- **Weights.**  `encode_weights`: round half to even, [−127, 127], per output
  channel the least-error exponent of three (the finest that does not clip, and two
  finer).
- **Block rule.**  `block_round`: d = the largest shift in [0, 7] at which the
  block's rne values fit [−128, 127]; one rounding per element; none fits → d = 0,
  saturated.  For the hardware this means a compare of the block's maximum and
  minimum per candidate shift — and so does the spec: rne is monotone, so a block fits
  where its extremes do, and `block_round` finds every block's d in one pass over the
  tensor (bit-identical to rounding it at each shift, tested so; 11× faster on an
  attention head's 2048 × 2048 P, which had made V-JEPA 2's 8-bit study 6× slower than
  its int16 one).
- **MatMul.**  `matmul`: block sums shifted by 7 − d into an accumulator at
  `f_x + 7 + f_w[n]`, two's complement over 40 bits.  The spec evaluates it exactly
  in float64 (|x · 2^(7−d)| < 2^14, partial sums < 2^53).  A static input takes any
  K; a blocked one needs whole blocks.
- **Requantization.**  `requant` / `requant_blocked`: a per-channel shift, rne,
  saturation (int8, or int16 where a row op reads the output).
- **Packed pair and offset.**  `pack_pair` / `unpack`: the 27-bit word and the
  extraction, checked over random and extreme 16-term chains; −128 weights break
  them.  `to_offset` / `offset_bias`: post-ReLU tensors stored at −128.

### 9.2 The LLM study's `i8` policy

`demo/chat/scripts/llm_study.py` gets:
- the policy modifier `i8` (ablations `i8lin`: 16-bit attention; `i8h16`: 16-bit LM
  head);
- `Model.lin8` and `Model.attn8_head` on `int8_spec`;
- a second calibration pass, `I8Cal`.  It picks the static operands' int8 exponents
  (q per head, K / V per KV head, the o input per tensor) by least squared error over
  the maximum's exponent and 7 finer ones, and the blocked inputs' int16 exponent
  E₈ + 8.

Tested on the tiny Llama: `inference-scheduler/test/test_int8_llm.py`, 4 cases, a
linear and an attention head bit-exact with the spec.

Two findings from bringing it up, both now requirements of the spec:
1. **Static operands need least-error exponents.**  The int16 exponent − 8 gave
   some heads an int8 step of 8, and ppl 1009.
2. **A blocked tensor's producer must round from a grid finer than its finest
   block.**  The int16 formats keep the norm and SiLU outputs at Q8.8, which protects
   the int16 weights; at 8 bits the weights no longer need it.  Taken as the base,
   Q8.8 left the blocks 4–6 bits short.  The row-ops unit's NORM / MULACT must round
   to blocks from their internal precision, not from the int16 they write today.

SmolLM2-135M, the study's 3 held-out windows (float 15.598), 12 greedy answers:

| policy | ppl | Δ | top-1 held-out | KL | identical answers |
|---|---:|---:|---:|---:|---:|
| `pow2+sink+p12+vsmx+rowops+drope` (int16, deployed) | 15.600 | +0.01 % | 0.968 | 0.0025 | 4/12 |
| `…+i8` | 15.893 | +1.9 % | 0.922 | 0.018 | 1/12 |
| `…+i8h16` (LM head 16-bit) | 15.824 | +1.45 % | 0.924 | 0.015 | 1/12 |
| `…+i8lin` (attention 16-bit; before the base fix) | 15.904 | +2.0 % | 0.934 | 0.017 | – |
| torch screen, same windows: everything 8-bit / linears only | 15.752 / 15.615 | +1.0 / +0.1 % | | | |

Bisection of the gap to the screen (a scratch ppl, float 15.656, LM head 16-bit):

| | o input static | o input blocked |
|---|---:|---:|
| the screen's linears in the study's float model | — | 15.688 (+0.21 %) |
| the study's 8-bit linears | 15.783 (+0.81 %) | 15.739 (+0.53 %) |
| + the study's 8-bit attention | 15.875 (+1.40 %) | 15.841 (+1.18 %) |

What the bisection shows:
- **Row ops.**  The integer row ops add nothing: on the float-row-ops base the same
  `i8h16` gives 15.817.
- **The static o input** costs ~0.25 %.  ConvKernel's P·V should write blocks: its
  drain sees all of a token's channels.
- **The 8-bit attention** costs ~0.6 %, against ~0.2 % in the screen.  The screen
  quantized q / K before RoPE and never rounded the sink row.  The sink is not the
  cause: 2 of 180 sink rows clip, and protecting them is worse (15.953).
- **The operand ablation** (one of q, K, V, P back at 16 bits) is §9.3.

### 9.3 The attention's operands, and the evaluation's resolution

With one operand at a time back at 16 bits (the rest as in `i8h16`, o input static):

| | q16 | k16 | v16 | p16 | all 8-bit |
|---|---:|---:|---:|---:|---:|
| ppl (scratch definition, float 15.656) | 15.886 | 15.912 | 15.860 | 15.899 | 15.875 |

No single operand accounts for the attention's ~0.6 %.  The spread between these
runs (±0.04, ~0.3 %) is the resolution of 3 windows of 1024 tokens, so the
attention's cost and the study-vs-screen gap below ~0.3 % need the full 12
held-out windows.

The study gets the modifier `i8ob`: P·V writes the o input as blocks of 32 straight
from its accumulator (`requant_blocked` per head; base `pvb`, the int8 exponent of
the calibration maximum).  The o linear re-derives the same values: the block rule is
idempotent on values, `test_rule_is_idempotent_on_values`.  On the 12 windows: §9.4.

### 9.4 SmolLM2-135M on all 12 held-out windows

`llm_study.py study --windows 12`: `--windows` now asks `build_data` for that many
windows, up to what the held-out text holds; before, it could only shrink the
profile's 3.  Float 18.156 is the torch screen's float on the same windows.

| policy | ppl | Δ | top-1 held-out | KL held-out |
|---|---:|---:|---:|---:|
| `pow2+sink+p12+vsmx+rowops+drope` (int16, deployed) | 18.192 | +0.20 % | 0.965 | 0.0028 |
| `…+i8` (o input static) | 18.495 | +1.87 % | 0.911 | 0.019 |
| **`…+i8ob`** (o input blocked) | **18.456** | **+1.65 %** | **0.915** | **0.018** |
| torch screen: everything 8-bit, o static (§3.3) | 18.376 | +1.21 % | 0.922 | |

What these show:
- **The o input.**  A blocked o input is worth 0.2 points: P·V writes blocks (§6
  item 2 changes accordingly: no static o input).
- **The integer spec costs ~0.4 points more than the screen.**  About 0.2 of that is
  the int16 base's own cost on these windows.  The rest is the bounded P window,
  the int16 producers' double rounding, and the screen's pre-RoPE q / K, each below
  this evaluation's resolution on its own (§9.3).
- **The gate.**  +1.65 % sits above the phase's ≤ +1.5 % gate.  The levers, in order
  of cost:
  1. the LM head (~0.5 points, §9.2) at 16 bits or W8A16;
  2. fine-tuning against the integer spec (`qat.py` against the spec, not the
     screen);
  3. per-channel smoothing of q / K before RoPE (the screen's form).

### 9.5 Levers 1 and 2: the LM head, and fine-tuning against the spec (8 bits wherever possible)

**Lever 1, the LM head as W8A16.**  The head keeps 8-bit weights, so its 28 MB halve,
and reads its input at 16 bits: the modifier `i8hw`, `int8_spec.matmul_w8a16`, an int16
× int8 product per DSP, unpacked.
- **Where it runs.**  The head only ever runs as a one-row GEMV on MatmulKernel: in
  prefill it reads only the last row.  So the 16 × 8 mode is needed in the GEMV path
  alone.
- **Speed.**  That path is weight-bandwidth bound, and the 16-bit input costs it
  nothing.
- **Accuracy.**  `…+i8ob+i8hw` on the 12 windows: ppl **18.409 (+1.39 %)**, top-1 0.918,
  KL 0.016, against `…+i8ob`'s 18.456 (+1.65 %).

**Lever 2, distillation against the integer spec.**  `demo/chat/scripts/llm_qat.py`
trains the linears' weights of SmolLM2-135M.  Its forward follows `int8_spec` with the
policy's own 8-bit formats: `llm_study.py formats --base <policy>+i8ob` now runs the
`I8Cal` pass and writes the 8-bit classes into the same exponents table.
- the weights' per-channel exponents chosen by the spec's rule at every step;
- the linears' inputs in bounded blocks, the o input blocked;
- q / K / V static per head after RoPE, P in blocks of 32 keys;
- the LM head at 8 bits, frozen (tied to the embedding);
- straight-through rounding.

Training ran 1000 steps of KL to the float teacher on WikiText-2 train: 4 × 256 tokens
a step, AdamW 1e-5, 50 warmup steps then cosine, 69 min on the GTX 1050.  The trained
weights were saved as a float32 checkpoint and judged by the bit-exact study, which
recalibrates its formats on them.  12 windows, against the original float 18.156:

| | ppl | Δ | top-1 held-out | KL held-out | identical answers |
|---|---:|---:|---:|---:|---:|
| original, `…+i8ob` (everything 8-bit) | 18.456 | +1.65 % | 0.915 | 0.018 | – |
| original, `…+i8ob+i8hw` | 18.409 | +1.39 % | 0.918 | 0.016 | – |
| **fine-tuned, `…+i8ob` (everything 8-bit)** | **18.307** | **+0.83 %** | **0.930** | **0.013** | **2/12** |
| fine-tuned, `…+i8ob+i8hw` (LM head W8A16) | 18.270 | +0.63 % | 0.936 | 0.011 | 2/12 |
| int16, deployed | 18.192 | +0.20 % | 0.965 | 0.0028 | 4/12 |

The fine-tuned model's own float ppl is 18.151, so fine-tuning recovered the
quantization loss rather than moving the model.  Its top-1 and KL are measured against
that float.

**Result: with fine-tuning, SmolLM2-135M runs entirely at 8 bits within the gate.**
Weights, linear inputs, K, V, q, P and the LM head are all 8-bit, at +0.83 % ppl.  With
the head's input at 16 bits (W8A16) it is +0.63 %.  Both are recorded for phase 2 to
choose.  The head's 16 × 8 mode costs MatmulKernel's GEMV little, but "8-bit wherever
possible" makes the all-8-bit head the default.

The pipeline, reproducibly:
1. `llm_study.py formats --base pow2+sink+p12+vsmx+rowops+drope+i8ob --out F.json`;
2. `llm_qat.py ASSETS F.json OUT --train-text wikitext2_train.txt --steps 1000`;
3. `llm_study.py study --assets OUT --policies …+i8ob,…+i8ob+i8hw --windows 12`.

Open for the other models: the training text matches the evaluation's domain here
(WikiText-2).  On the chat prompt set (`tf`: chat prompts and float's greedy answers,
not WikiText) the signal is mixed:
- KL improved, 0.022 → 0.017;
- top-1 fell, 0.943 → 0.931, each against its own model's float.

The chat models' fine-tuning should therefore distill on chat-style text as well
(float's own answers to prompts, LLM-QAT style), and be judged on answer quality.

### 9.6 The other models: their 8-bit paths

Every shipped model's study now has an 8-bit policy on `int8_spec`, with the LLM's
rules (§9.2):
- int8 weights per output channel;
- a kernel's input int8 in blocks of 32 along the reduction axis, rounded from its
  producer's int16 grid at the class's E₈ + 8, or static where the hardware writes it
  so;
- the attention per §6.3: q, K, V static per head at least-error exponents, P in
  blocks of 32 keys;
- a reduction axis that is not whole blocks padded to them (SmolVLA's expert, 720
  wide; the tests' tiny models), as the kernels pad to their granules anyway;
- outputs rne to int16 wherever a host op, a row op or VectorOP reads them;
- the first layer reads the sensor's integers exactly: uint8 pixels as int8 with the
  −128 offset (the vision encoders), 16-bit audio through the W8A16 mode (Moonshine's
  conv1).

| model | study script | the 8-bit path | policy |
|---|---|---|---|
| SmolLM2-360M | `llm_study.py` | §9.2 | `…+i8ob` |
| SmolVLM-256M | `vlm_study.py` | the vision encoder: `VisionModel.pe8`, `Model.lin8`, `attn8_head`; `vision_i8cal` (`I8Cal` over the encoder, the connector's input blocked); `vpolicy_spec` | vision `…+rowops+i8ob`, text `…+drope+i8ob` |
| V-JEPA 2 ViT-L | `vjepa2_q.py`, `vjepa2_study.py` | the vision path plus `VJEPA2.attend`; `i8_calibrator` over the encoder, the pooler and the cross layer (the classifier's input blocked), the errors summed from the worker processes | `…+rowops+i8ob` |
| SmolVLA | `smolvla_q.py`, `vla_study.py` | `Dec.lin` → `lin8`, `attn_mask` → `attn8_head`; `i8_calibrators` / `i8_formats`: the expert's self layers read the VLM's caches, so they take its k8 / vc8 | `…+rowops+i8ob` |
| Moonshine tiny / base | `moonshine_q.py`, `asr_study.py` | `QM.kmm8`, `attention8`, conv1 W8A16; the o input static (heads of 36 / 52 channels are not whole blocks); `i8_calibrator` / `i8_formats` | `opt+i8` |
| BERT-base | `bert_study.py` | `Bert._gemm8` (blocks from the Q8.8 tensors at calibrated bases, the bias in the accumulator), `_attn8`; `i8_calibrate` on examples outside the evaluation set | `sched+vsmx+iln+i8` |
| Piper | `piper_vits.py`, `piper_study.py` | `kconv8`: every flow / decoder conv on the 8-bit ConvKernel, its input in blocks of 32 channels; selected convs W8A16 (`Quant(a16=…)`) | `opt+i8` and variants |
| LightStereo-S | `stereo_study.py` | `Num.conv8` (every conv, the stripes as one conv) | `pow2+i8` |
| ResNet-18, MobileNet v1 / v2, LeNet, mnist-8, YOLOv5n | `demo/image_classification/scripts/onnx_i8.py` (new: the ONNX graph in float64 and on the 8-bit kernels), `cnn_i8_study.py` (new), `yolo_study.py i8` | below | `i8`, `i8b`, `i8ba`, `i8bc` |

**The ONNX models** have no exponents today (the scheduler runs them at Q8.8), so the
8-bit path calibrates its own (`onnx_i8.calibrate`): per tensor the least-error int8
exponent over float runs, unsigned [0, 255] where the calibration saw no negative value
(the −128 offset folded into the consumer's bias).  The tensors that must share an
exponent (MaxPool, Resize, the views, a Concat's inputs and output) share it.  Relu /
Clip fold into the Conv or Add before them; x · Sigmoid(x) is one SiLU.  The policies
differ in which tensors are blocked (`policy_options`):
- `i8`: every tensor static;
- `i8b`: a Conv output that only Convs read is written in blocks (ConvKernel's drain);
- `i8ba`: the same for any writer (VectorOP's SiLU / Add with a block maximum too);
- `i8bc`: and a Concat that only Convs read is the host's copy, written in blocks;
- modifiers `+a16` (a Conv output that only an activation reads stays int16) and `+in16`
  (the input image int16, the first Conv in the W8A16 mode).

Shared pieces in `llm_study.py`: `I8Sse` (the least-error search, which `I8Cal` now
subclasses), `I8Cal(layers=, final_layer=, blocked=, final=, src=)`, `Model.out16`,
`spec_with_mods` (the 8-bit modifiers after another study's policy table).

Tests: `inference-scheduler/test/test_int8_cnn.py` (6: the evaluator equals
onnxruntime; every kernel output of the 8-bit run equals the exact value of its
operands rounded into its format, static and blocked) and `test_int8_models.py` (10:
on the tests' tiny vision, V-JEPA 2, SmolVLA and Moonshine models, the formats cover
every attention layer, the patch embedding and Moonshine's conv1 equal the spec, the
8-bit model is close to float).

### 9.7 The other models: results (no fine-tuning)

Each model against its float reference and its shipped int16 policy, on the yardstick of
its plan.  Runs of 2026-11-23 on the dev PC (scratch logs in
`/mnt/data/cormorant_repro/tmp/claude_scratch/int8/logs/`).

**Pass as they are:**

| model | data | float | int16 (shipped) | 8-bit |
|---|---|---|---|---|
| ResNet-18 | 500 Imagenette val images, 1000-way top-1 | 73.40 % | — | `i8` 73.20 %, `i8b` **73.40 %** (agreement with float 96.6 / 95.6 %) |
| LeNet | MNIST test, 9800 images | 97.38 % | 97.35 % (LENET_PLAN) | `i8b` **97.33 %** (agreement 99.8 %) |
| mnist-8 | MNIST test, 9800 images | 98.89 % | — | `i8` **98.91 %** (agreement 99.97 %) |
| Moonshine tiny | 200 LibriSpeech test-clean utterances, WER | 4.49 % | 4.58 % (`opt`) | `opt+i8` **4.60 %** (tf top-1 0.989 against 0.991; encoder output rel. 0.083 against 0.063) |
| BERT-base (SQuAD 1.1) | 60 single-window dev examples, EM / F1 | 93.3 / 96.5 | 93.3 / 97.1 (`sched+vsmx+iln`), 59 / 60 spans as float's | `…+i8` **93.3 / 96.5**, 60 / 60 spans (mean max logit error 1.19 against 1.30) |
| Moonshine base | the same, WER | 3.02 % | 2.93 % (`opt`), 180 / 200 transcripts as float's | `opt+i8` **2.96 %**, 181 / 200 (tf top-1 0.9967 against 0.9958; encoder output rel. 0.057 against 0.087) |
| V-JEPA 2 ViT-L (SSv2) | 24 Something-Something v2 validation clips, 174-way top-1 / top-5 | 66.7 / 87.5 % | 66.7 % (`pow2+p12+vgelu+vsmx+rowops`), top-1 agreement 1.000 | `…+i8ob` **66.7 / 87.5 %**, top-1 agreement 1.000 (top-5 overlap 0.967 against 0.983; KL 0.0035 against 0.0020; logits rel. 0.054 against 0.034, encoder output 0.34 against 0.18) |

V-JEPA 2's 8-bit run took 7234 s for the 24 clips (~800–1000 s a clip in a worker, beside
the 360M fine-tuning; int16 ~400 s): the P rounding of 384 heads a clip still costs ~0.5 s
each after §9.1's speed-up.  The encoder output's error doubles, but the attentive pooler
averages it out (pooled row 0.078 against 0.045) and no clip's class moves.

**Within the yardstick, with a visible cost:**

- **SmolVLA** (24 evaluation samples, 3 cameras, 50-action chunks; the actions against
  float with the same noise, normalised units, the first 6 dims):

  | policy | mean \|d\| | first 10 | rel. | vision features rel. | MAE to the recorded actions |
  |---|---:|---:|---:|---:|---:|
  | float with another noise (the policy's own variability) | 0.405 | 0.228 | 0.660 | – | 0.676 |
  | int16 `pow2+p12+vgelu+vsmx+rowops` | 0.027 | 0.013 | 0.040 | 0.053 | – |
  | `…+i8ob` (vision, VLM and expert 8-bit) | 0.135 | 0.079 | 0.221 | 0.088 | 0.628 (float 0.655) |

  The 8-bit chunk moves a third of what another noise draw moves it, and its error to the
  recorded actions is float's; but it is 5× int16's deviation.
- **SmolVLM-256M** (24 COCO images with prompts; answers teacher-forced on float's):

  | vision / text | features rel. | answer top-1 | KL | identical answers |
  |---|---:|---:|---:|---:|
  | int16 / int16 | 0.055 | 0.971 | 0.0033 | 8 / 24 |
  | `…+i8ob` / int16 | 0.094 | 0.956 | 0.0100 | 5 / 24 |
  | int16 / `…+i8ob` | 0.055 | 0.914 | 0.0181 | 2 / 24 |
  | `…+i8ob` / `…+i8ob` (everything 8-bit) | 0.094 | 0.905 | 0.0260 | 4 / 24 |

  The text model's held-out ppl (one 1024-token WikiText window): float 12.221, int16
  12.208, 8-bit text 12.475 (+2.1 %).
  - The 8-bit vision encoder triples the answers' KL; its error is in the linears, not
    the attention (the vision ablation: 0.105 with every operand 8-bit, 0.100 with the
    attention at 16 bits, 0.098 with the o input blocked).
  - The 8-bit text model costs more: SmolVLM's text model is SmolLM2-135M-sized, and
    like 135M (§9.4–§9.5) it needs fine-tuning — `llm_qat.py` on its text weights, with
    the image prompts' answers in the distillation text.

**Need more than the plain scheme:**

- **SmolLM2-360M** (12 held-out windows; float ppl 13.798): int16 13.848 (+0.36 %,
  top-1 0.974, KL 0.0043, 9 / 12 answers identical); `…+drope+i8ob` (everything 8-bit)
  **14.049 (+1.82 %)**, top-1 0.919, KL 0.020, 3 / 12 identical.  Like 135M before
  fine-tuning (+1.65 %, §9.4), outside the +1.5 % gate.  Fine-tuned (§9.9: AdamW in
  host RAM, the teacher's top 64 on disk, on the 4 GB GPU) it is **13.897 (+0.72 %)**,
  inside the gate.

- **YOLOv5n** (COCO128, 128 images, mAP@0.5:0.95; float 0.349, int16 0.343).  Every
  YOLO conv feeds a SiLU, so `i8b` blocks nothing and every activation is static per
  tensor: `i8` 0.327 (−2.2 points).  The ablation on 64 images (head maps' rel. L2
  against float: a finer measure there than mAP):

  | policy | mAP@0.5:0.95 (64 images, float 0.369) | head maps rel. L2 |
  |---|---:|---:|
  | `i8` | 0.344 | 5.30 % |
  | `i8ba` (VectorOP's SiLU writes blocks) | 0.356 | 4.16 % |
  | `i8bc` (+ the Concat copies) | 0.345 | 4.18 % |
  | `i8+a16` (a Conv output into its SiLU at int16) | 0.342 | 4.57 % |
  | `i8+in16` (the image exact) | 0.346 | 5.05 % |
  | `i8ba+a16+in16` | 0.354 | 2.68 % |

  All three together reach int16's head error (2.50 % on 128 images).  On the 128
  images:

  | policy | mAP@0.5:0.95 | head maps rel. L2 |
  |---|---:|---:|
  | float | 0.349 | – |
  | int16 (the scheduler's simulation, YOLO_PLAN) | 0.343 | 2.50 % |
  | `i8` | 0.327 | 5.6 % |
  | `i8ba+a16+in16` | 0.335 | 2.67 % |
  | `i8ba+a16` | 0.331 | 2.63 % |
  | `i8ba+in16` | 0.339 | 5.43 % |

  mAP on 128 images moves by ±0.4 point between variants of very different head error,
  so the head maps' error is the better guide below 0.5 point.  The 8-bit variants
  stay 0.5–1.5 points under float and up to 1 point under int16.  The
  hardware this asks for: VectorOP's activation unit writing blocks (a block maximum
  beside the softmax unit's), the SiLU fused into ConvKernel's drain or a 16-bit conv
  output into it, and the input normalisation folded into the first conv (uint8 pixels
  exact, as the vision encoders do).  The remaining gap is a case for fine-tuning
  (§9.8).
- **MobileNet v2** (500 Imagenette images; float 77.40 %): `i8` 78.40 %, `i8b` 76.20 %,
  but with only 91.4 / 90.4 % agreement with float and the logits 23 / 21 % off: the
  network is fragile at 8 bits.  Its projection convs and residual adds feed VectorOP's
  ADD, so under `i8b` those tensors stay static per tensor, and their channels' ranges
  differ widely.  The phase-0 screen, with every conv input in blocks, kept 78.70 against
  78.80 (§3.4).  `i8bv` lets VectorOP read and write blocks (per-block pre-shifts of its
  operands, the block-maximum writer YOLO needs too): 61 of the tensors blocked against
  36, **78.00 %, agreement 94.4 %, logits 15 % off**; with the depthwise inputs per
  channel and the image exact (`i8bv+dwc+in16`, as for the stereo backbone below) **77.80 %,
  agreement 94.4 %, logits 13 % off**.
- **MobileNet v1** (500 Imagenette images; float 81.00 %): `i8` 80.20 %, `i8b` 79.40 %,
  agreement 90.0 / 88.4 %, logits 26 / 30 % off; `i8bv+dwc+in16` 80.20 %, agreement 90.6 %.
  Traced tensor by tensor, the error grows steadily through the 27 convs (5 % after the
  first block, 21 % at the 12th, 38 % at the last pointwise conv): the ReLU6 activations
  span [0, 6] at a step of 2^-5 while most values are far smaller — this TF checkpoint is
  the classic case for quantization-aware training (TF's own int8 MobileNet v1 is
  trained so).  Fine-tuning both MobileNets with `onnx_qat.py` is queued.
- **LightStereo-S** (the 15 Middlebury + 27 ETH3D pairs; EPE / bad-2 / pixels more than
  1 px from float): float 0.633 px / 4.44 %; int16 `pow2+pc5` 0.627 / 4.36 % / 3.35 %;
  `pow2+i8` **0.679 / 4.91 % / 4.81 %**.  ETH3D is unchanged (0.464 against 0.462 float);
  Middlebury loses (1.065 against 0.941 float, 7.3 % of pixels off by more than 1 px
  against 3.6 % for int16).
  - **Where:** one stage at a time at 8 bits (`pow2+pc5+i8@<stage>`, every 3rd pair, 14
    pairs; EPE float 0.509, int16 0.513, `pow2+i8` 0.592): the MobileNetV2 backbone alone
    0.584, the FPN 0.514, the aggregation and the attention as int16 — the backbone
    carries the whole loss.
  - **Why, and the fix:** a depthwise conv sums one channel's taps, so blocks of 32
    *channels* mix unrelated channels and a small one loses its precision.  Its input
    static per channel instead (`dwc`; free in the hardware: each output channel reads
    one input channel, so the exponent folds into its output shift, and the producer's
    drain already shifts per channel), and the stem in the W8A16 mode (`stem16`: what
    folding the normalisation into it gives, the uint8 pixels exact).  On the worst pair
    (PianoL): float 1.163 px, int16 1.211, `pow2+i8` 1.279, `+dwc` 1.243,
    `+dwc+stem16` **1.212**.
  - **All 42 pairs with the fix** (`pow2+i8+dwc+stem16`): EPE 0.668, bad-2 4.80 %,
    3.62 % of pixels more than 1 px from float (int16 3.35 %), and a mean distance from
    float of **0.254 px — int16's exactly**.  So the 8-bit model is as faithful to float as
    the int16 one; int16's EPE against the ground truth (0.627, under float's 0.633) is
    luck in the direction of its error.  Middlebury 1.000 against int16's 0.968, ETH3D
    0.483 against 0.438.  Fine-tuning would be the next lever (the study's model is torch
    already).
- **Piper** (11 sentences, against float with the same noise; the model's own
  variability, another flow noise: log-mel distance 2.64 dB):

  | policy | SNR mean / min (dB) | log-mel dist. (dB) | pause floor (dBFS) |
  |---|---|---:|---:|
  | int16 `opt` (shipped) | 22.5 / 11.3 | 0.19 | −67.5 |
  | `opt+i8` (every conv 8-bit) | 16.0 / 4.9 | 0.88 | −61.9 |
  | flow 8-bit, decoder int16 | 16.5 / 4.8 | 0.28 | −67.8 |
  | flow int16, decoder 8-bit | 20.6 / 10.6 | 0.84 | −61.8 |
  | flow W8A16, decoder 8-bit | 19.2 / 14.7 | 0.85 | −61.1 |
  | flow W8A16, decoder 8-bit, the waveform conv (`dec.post`) W8A16 | 19.2 / 14.7 | 0.71 | −61.5 |
  | flow W8A16, decoder 8-bit, the last stage and `dec.post` W8A16 | 19.3 / 14.7 | 0.44 | −62.7 |
  | flow 8-bit, decoder 8-bit, `dec.post` W8A16 | 16.0 / 4.9 | 0.73 | −62.3 |

  The flow's coupling layers carry the waveform's phase: at 8 bits their error lowers
  the SNR, which W8A16 repairs.  The decoder's error is spectral: +0.65 dB log-mel and a
  6 dB higher noise floor in pauses, still a third of the model's own variability.  The
  last upsampling stage (~40 % of the decoder's MACs: 64 channels at 256× the frame
  rate) at W8A16 halves it, at the cost of the packing there.  Whether the all-8-bit
  decoder is audible is a listening test: `eval00` / `eval10` `_float`, `_opt` (int16)
  and `_opt_i8` WAVs in `demo/tts/assets/piper-lessac-medium/study/`.

### 9.8 YOLOv5n fine-tuned for the 8-bit kernels

`demo/object_detection/scripts/yolo_qat.py` on `demo/image_classification/scripts/onnx_qat.py`
(`Net`: an `onnx_i8` graph in torch; `distill`; `export`; also behind `cnn_i8_study.py
qat` for the classifiers): the cut graph's forward the spec of an `onnx_i8` policy
(`i8ba+a16+in16`), straight through:
- every Conv's weights int8 per output channel (the spec's exponent of three, chosen at
  every step);
- each tensor at its calibrated format: the SiLU outputs only Convs read in blocks of
  32 channels, the rest static per tensor, the Conv outputs into a SiLU and the image at
  16 bits;
- the formats from `onnx_i8.calibrate` on 32 of the training images, fixed while
  training.

Distillation from the float model: the mean squared difference of the sigmoids of the
three head maps.  Unlabeled images: COCO val2017 (5000; none of COCO128's; the archive's
SHA-256 `4f7e2ccb…ef82f05`), letterboxed to 640, random flips.  3000 steps of 4 images,
Adam 2e-5, 50 warmup steps then cosine: 61 min on the GTX 1050 with the calibration on the loaded CPU (the forward checked
against the emulator first: float equal, quantized 1.6–2 % apart, both 3.2 % from float).
The fake-quantisation helpers are shared with `llm_qat.py` (`demo/chat/scripts/int8_fq.py`).

Judged bit for bit by `yolo_study.py i8 --onnx` (the trained weights back in the ONNX
graph, recalibrated on every 4th COCO128 image), all 128 images:

| | mAP@0.5 | mAP@0.5:0.95 | head maps rel. L2 vs float |
|---|---:|---:|---:|
| float (the original) | 0.545 | 0.349 | – |
| int16 (the shipped datapath) | 0.543 | 0.343 | 2.50 % |
| 8-bit `i8ba+a16+in16`, original weights | 0.536 | 0.335 | 2.67 % |
| **8-bit `i8ba+a16+in16`, fine-tuned** | **0.543** | **0.343** | **1.90 %** |
| fine-tuned weights in float | 0.547 | 0.337 | – |

**Result: fine-tuned, YOLOv5n at 8 bits equals the shipped int16 datapath** (mAP 0.3427
against 0.3429, 0.6 point under float), with less error than int16 in its head maps.  The
fine-tuned weights are worse in float: they are trained for the 8-bit forward, which is
the one deployed.

**The MobileNets** (`cnn_i8_study.py qat`: the same `onnx_qat`, the KL of the logits,
Imagenette's training images outside the calibration ones with random flips, 2000 steps of
16, Adam 1e-5, ~33 min each on the GTX 1050), policy `i8bv+dwc+in16`, 500 Imagenette
validation images:

| | top-1 | agreement with float | logits rel. |
|---|---:|---:|---:|
| MobileNet v1, float | 81.00 % | – | – |
| MobileNet v1, 8-bit, original weights | 80.20 % | 90.6 % | 0.264 |
| **MobileNet v1, 8-bit, fine-tuned** | **80.20 %** | **96.6 %** | **0.081** |
| MobileNet v1, fine-tuned weights in float | 77.60 % | – | – |
| MobileNet v2, float | 77.40 % | – | – |
| MobileNet v2, 8-bit, original weights | 77.80 % | 94.4 % | 0.129 |
| **MobileNet v2, 8-bit, fine-tuned** | **78.00 %** | **98.4 %** | **0.086** |
| MobileNet v2, fine-tuned weights in float | 78.20 % | – | – |

On 1500 validation images (150 a class): MobileNet v1 float 81.80 %, fine-tuned 8-bit
**81.47 % (−0.33 point), agreement 96.0 %**; MobileNet v2 float 77.00 %, fine-tuned 8-bit
**77.47 % (+0.47), agreement 97.7 %**.  Fine-tuning brings both MobileNets as close
to float as ResNet-18 is without it (96.6 % agreement), and within the 0.5-point gate.

### 9.9 SmolLM2-360M: fine-tuning on the 4 GB GPU

135M's recipe (§9.5: student, teacher and AdamW on the GPU) needs ~5.2 GB for 360M: the
fp32 weights 1.45 GB, the linears' gradients 1.26 GB, AdamW's two moments 2.5 GB.
`llm_qat.py` gains:
- `--topk K`: the teacher runs first, alone on the GPU, over every training window
  (stored: the K most likely tokens' log-probabilities, 64 here, on the host) and the
  evaluation windows' argmax; then it leaves, and the loss is the KL over those K,
  renormalised;
- `--groups 2`: every other layer trains in a step (half the gradients held);
- `--optim adamw-cpu`: AdamW's state and master weights in host RAM, the step's gradients
  copied down and the updated weights back;
- with 128-token windows × 8 accumulations the peak is 3.1 GiB.

A first run with Adafactor in place of AdamW (`--optim adafactor`: factored second
moments, no momentum) fitted the GPU but **degraded the model**: evaluation ppl 13.73 →
14.36 at step 250, agreement flat, while 135M's AdamW run improved by then (17.23 → 17.08,
0.923 → 0.934).  The second run, with the host-RAM AdamW, degraded the same way (ppl
14.41 at step 250), so the optimizer was not the cause: the loss was.  It renormalised the
teacher over its 64 most likely tokens, so the student was trained to put all its mass
there; that sharpens it — the argmax agreement stays, but the ground-truth tokens outside
the teacher's top 64 lose probability, and the perplexity rises.  The loss is now the
exact KL of the coarse distribution: the teacher's top 64 at their true probabilities and
one bucket for the rest of the vocabulary.  The third run (AdamW in host RAM, the
corrected loss, the teacher's top-k cached for reruns: 17 min of teacher, then ~16 s a
step) improves from the start:

| step | eval ppl (4 windows) | agreement with float |
|---:|---:|---:|
| 0 | 13.733 | 0.926 |
| 100 | 13.620 | 0.936 |
| 200 | 13.605 | 0.935 |
| 300 | 13.621 | 0.938 |
| 400 | 13.623 | 0.940 |
| 500 | 13.611 | 0.938 |
| 600 | 13.591 | 0.940 |
| 700 | 13.641 | 0.938 |
| 800 | 13.567 | 0.939 |
| 900 | 13.584 | 0.935 |
| 1000 | 13.640 | 0.938 |

The gain comes in the first 100 steps; the 4-window evaluation then holds within its
noise.  The 1000 steps took 4.6 h (~16 s a step alone, ~22 s beside V-JEPA 2's study).
The step-1000 weights, judged bit for bit by `llm_study.py study` on the 12 windows
(recalibrated on them), against the original float 13.798:

| | ppl | Δ | top-1 held-out | KL held-out | top-1 / KL prompt set | identical answers |
|---|---:|---:|---:|---:|---:|---:|
| original, `…+drope+i8ob` (everything 8-bit) | 14.049 | +1.82 % | 0.919 | 0.020 | 0.935 / 0.016 | 3/12 |
| **fine-tuned, `…+drope+i8ob`** | **13.897** | **+0.72 %** | **0.931** | **0.015** | **0.941 / 0.013** | **2/12** |
| fine-tuned, `…+drope+i8ob+i8hw` (LM head W8A16) | 13.878 | +0.58 % | 0.936 | 0.013 | 0.945 / 0.012 | 5/12 |
| int16, deployed | 13.848 | +0.36 % | 0.974 | 0.0043 | – | 9/12 |

The fine-tuned model's own float ppl is 13.791 (the original's 13.798), so here too
fine-tuning recovered the quantization loss rather than moving the model; its top-1, KL
and identical answers are against that float.  Unlike 135M's, the prompt set improved
too (top-1 0.935 → 0.941, KL 0.016 → 0.013), though the training text was WikiText alone.

**Result: with fine-tuning, SmolLM2-360M runs entirely at 8 bits within the gate, at
+0.72 % ppl** (135M: +0.83 %); with the head's input at 16 bits +0.58 % (135M: +0.63 %).
The judgement took 47 min, its 8-bit pass 36 min (4.1 h before §9.1's `block_round`
speed-up).

## 10. Phase 2 log: the 8-bit kernels

### 10.1 MatmulKernel8: the contract (2026-11-24)

The maintainer's choice for the first 8-bit kernel is an **unpacked datapath**, against
§5.3's packed pairs.  The activations are widened as they load: each int8 element
becomes `x · 2^(7 − δ)` (15 bits) in the A panel, so the block shift needs no logic in
the MAC array.  One int8 weight times one activation per DSP48E2, 16 beat lanes × 4
panel rows per lane, 40-bit accumulators:
- **GEMV:** 32 MAC/cycle, port-bound (2 ports × 16 int8 weights a cycle): twice
  today's decode rate on the same 138 DSPs;
- **GEMM:** 128 MAC/cycle, as today (the packed pairs would double it, at the cost of
  field extraction, δ shifts and two 40-bit accumulators per DSP in a fabric already
  at 98 % of its CLBs);
- **W8A16** (the LM head, §9.5): free, since an int16 A row enters the same 16-bit
  panel unshifted.

`kernels/matmul_i8_rtl/` is a fork of `kernels/matmul_rtl/` (modules `m8_*`, top
`MatmulKernel8`, VLNV `xilinx.com:hls:MatmulKernel8:1.0`, driver `xmatmulkernel8`): a
separate IP, so the 8-bit and int16 kernels never share a module or VLNV.  Its
reference is the Python spec (`int8_spec.matmul` / `matmul_w8a16` / `requant`) through
`scripts/gen_fixtures.py`, as RowOpsKernel's is `rowops_spec.py`.  The testbench's
C++ oracle (`tb/verilator/m8_ref.h`) checks the RTL on random cases and is itself
checked against the fixtures.

**DDR layouts.**
- **A:** row-major n × k, int8 or int16 (`fmt.a`), rows at any byte.
- **δ plane** (blocked A only): one byte per block of 32 elements (its low 3 bits;
  the others 0), row-major n × k/32 at `d`.  It is a plane of its own, beside the
  tensor, for every kernel that writes or reads blocked tensors (the row-ops unit,
  ConvKernel's drain, the softmax unit), so the elements keep their 16-byte alignment.
- **B:** int8 in [−127, 127], in today's three layouts with 1-byte elements:
  row-major, tile-major packed by 64 columns (32 in MatmulKernel, so that a tile row
  stays 4 beats long), and the ConvKernel image of kernel width
  kw.  The 8-bit ConvKernel keeps the image's index formula, so the LLM weights are
  still stored once.
- **Column parameters** at `p`: per output column 8 bytes, `{int32 bias, uint8 shift,
  3 bytes 0}`.  The bias is added to the column's 40-bit accumulator (sign-extended;
  0 for none; also the −128 offset of an unsigned A, `int8_spec.offset_bias`).  The
  shift s ∈ [0, 39] is `g − f_out`: per column, since the weights' exponents are.
- **C:** row-major n × m, int8 or int16 (`fmt.c`); only C's bytes are written.

**Arithmetic** (bit-exact with `int8_spec`):

    x'  = x · 2^(7 − δ)   (blocked int8)  |  x · 2^7  (static int8)  |  x  (int16, W8A16)
    acc = bias + Σ_k x'[k] · w[k][n]       (wraps at 40 bits)
    C   = sat(rne(acc / 2^s))              (int8 [−128, 127] or int16)

**Registers.**  Today's map keeps its offsets, and `a_to_b` gives way:

| offset | register |
|---|---|
| 0x00–0x74 | as MatmulKernel: ctrl, GIE, IER, ISR, a, b, c, n, k, m, batch, a / b / c_batch_stride (elements of each operand), b_packed, gemv_kw |
| 0x7C / 0x80 | d: the δ plane |
| 0x88 | d_batch_stride (bytes) |
| 0x90 / 0x94 | p: the column parameters |
| 0x9C | p_batch_stride (records; 0 broadcasts) |
| 0xA4 | fmt: b1:0 A (0 int8 static, 1 int8 blocked, 2 int16), b2 C int16 |

**Limits:**
- k ≤ 4096, and k % 32 == 0 for a blocked A;
- the GEMV image as today: k % (16 · kw) == 0 for kw > 1;
- shift ≤ 39.

**Architecture deltas from MatmulKernel** (doc/kernels/MATMUL_RTL_KERNEL.md):
- **Gearbox:** byte lanes (16 per beat) instead of 16-bit ones; runs count bytes.
- **Run types:** A, δ, B and P (column parameters) runs share each port's gearbox.
  Port 0 loads a step's parameters before its B runs, into one of two banks in the
  drain; a job with one column chunk loads them once.
- **A writer:** δ runs fill a small per-row table.  An int8 A beat (16 elements)
  becomes two 16-bit panel words in 2 cycles; an int16 beat is one word.  The panel is
  4 rows (2 per port) of 16-bit words, so the x prefetcher's K-index formulas stay as
  they are.
- **MAC lane:** 4 rows × 16 beat lanes, an int8 beat element on the DSP's B port, the
  16-bit tap on A, 40-bit accumulators in LUTRAM (ACC_D 64, so a chunk is ≤ 1024
  columns).
- **Drain:**
  1. lane sum and kw reduction at 40 bits;
  2. the column's bias;
  3. rne by the column's shift, saturated to int8 or int16;
  4. byte groups to a byte packer (an int16 word in two halves).

### 10.2 Progress

| step | state |
|---|---|
| contract (§10.1) | written |
| fork, RTL, testbench, fixtures | done: `kernels/matmul_i8_rtl`, [MATMUL_I8_RTL_KERNEL](../kernels/MATMUL_I8_RTL_KERNEL.md) |
| lint, Verilator gate (fixtures + random), perf | done: 24 fixtures (the oracle = int8_spec on all) + random cases bit-exact; GEMV 30.6–31.5 MAC/cycle (int16 kernel 15.4–15.9), GEMM 95–124 |
| OOC synthesis at 300 MHz, area | done: WNS +0.052 ns; 22.6 k LUT (int16 kernel 14.0 k), 18.9 k FF, 22 BRAM36 (38), 146 DSP (138) |
| netlist equivalence (`tools/neteq`) | – (needs a job set of its own) |
| **ConvKernel8**, step 1 of §10.3 | done: `kernels/conv_i8_rtl`, [CONV_I8_RTL_KERNEL](../kernels/CONV_I8_RTL_KERNEL.md): 19 fixtures (the oracle = int8_spec on all) + 4 000 random jobs bit-exact, DSP48E2 check 0 mismatches; ideal-memory cycles at the int16 grid's (depthwise 64 ch 56² 78.0 k → 65.8 k); OOC at 300 MHz WNS +0.031 ns, 18.8 k LUT (int16 13.7 k), 36.4 k FF, 46 BRAM tiles (60), 50 URAM (48), 518 DSP |
| ConvKernel8, step 2a: y blocked along pixels (P·V) | done: fmt b3, the dy plane at y's layout / 32; a scan pass per segment for the block shifts, then the output pass; 4 `requant_blocked` fixtures, 4 400 random jobs bit-exact; OOC 300 MHz WNS +0.050 ns, 22.1 k LUT (+3.3 k), 37.9 k FF |
| ConvKernel8, step 2b: y blocked along channels (CNN i8b) | done: fmt b4, the dy plane `[N][C/32][H][W]` (a blocked x's layout); m-tiles in pairs, the scans' fit masks ANDed per pixel, the δ run after the pair; 5 fixtures, 6 900 random jobs bit-exact; OOC 300 MHz WNS +0.037 ns, 23.8 k LUT (+1.7 k), 38.4 k FF |
| **VectorOPKernel8**, step 1 of §10.4: the CNN int8 element-wise ops | done: `kernels/vectorop_i8_rtl`, [VECTOROP_I8_RTL_KERNEL](../kernels/VECTOROP_I8_RTL_KERNEL.md): the RTL VectorOPKernel copied (every Q8.8 mode) + an int8 mode, 16 lanes; 20 int8 fixtures (`int8_spec.vop8`, the study's exact rounding asserted) + the 212 Q8.8 ones + 3 100 random jobs bit-exact; ideal memory 64 k ADD 4 419 cycles (Q8.8 8 514); OOC 300 MHz WNS +0.104 ns, 19.4 k LUT (the int16 kernel 9.6 k), 16.7 k FF, 30 BRAM36, 35 DSP |
| area pass (§10.5), step 1: the requantizers and VectorOPKernel8's lanes | done: −8.0 k LUT (MatmulKernel8 22.6 → 21.9 k, ConvKernel8 23.8 → 20.6 k, VectorOPKernel8 19.4 → 15.3 k); all three bit-exact (fixtures + 7 800 random jobs), 300 MHz OOC |
| area pass, step 2: VectorOPKernel8 at 8 int8 lanes without DIV, MatmulKernel8's drain at four columns | done: −4.7 k LUT (VectorOPKernel8 → 11.9 k, MatmulKernel8 → 20.6 k); bit-exact (fixtures + 4 400 random jobs), 300 MHz OOC; the int8 VectorOP at the Q8.8 element rate, GEMMs whose drain shows 3–16 % slower, GEMV unchanged |
| area pass, step 3: rounding by guard and sticky bits; ConvKernel8's δ word | done: −0.7 k LUT (ConvKernel8 → 20.0 k, MatmulKernel8 → 20.5 k); bit-exact (fixtures + 2 800 random jobs), 300 MHz OOC (ConvKernel8 WNS +0.018 ns) |
| ConvKernel8 packed (§10.6): two MACs per DSP, the block shift on the 16-term sums | done: 512 MAC/cycle on 288 DSPs (was 512); 19.5 k LUT (−0.5 k), 29.8 k FF (−8.2 k), 294 DSP (−224); bit-exact (fixtures, 2 800 random jobs, the DSP48E2 check), 300 MHz OOC (WNS +0.020 ns); int8 jobs at the same cycles, W8A16 at half the MAC rate |
| closing the LUT gap (§10.7): the camera path out of the 8-bit bitstream; RowOpsKernel8 (a copy) with TRANSPOSE's tile buffer in block RAM; ConvKernel8's biases in block RAM | done: RowOpsKernel8 24.4 k LUT (RowOpsKernel 27.2 k), ConvKernel8 18.2 k; bit-exact (RowOps fixtures + 4 135 random jobs and chains, ConvKernel8 fixtures + 3 600 random jobs); the 8-bit design ≈ 90.0 k LUT before PoolingKernel8 |
| **PoolingKernel8** (§10.8): MaxPool and the exact average on int8, no Lp | done: `kernels/pool_i8_rtl`, [POOL_I8_RTL_KERNEL](../kernels/POOL_I8_RTL_KERNEL.md); `int8_spec.pool8` (the finaliser's division checked exhaustively); 35 int8 fixtures + the Q8.8 ones (but Lp's) + 3 100 random jobs bit-exact; int8 at the Q8.8 element rate; OOC 300 MHz WNS +0.059 ns, 10.8 k LUT (PoolingKernel 10.7 k), 11 DSP (29) |

**What the first kernel taught:**
- **Packed B needs 64-column tiles at 8 bits.**  With 32 (MatmulKernel's), a tile row is
  2 beats.  That is under the accumulator loop's DMIN of 3, so packed GEMM ran at 82
  MAC/cycle; with 64 it runs at 124.  The scheduler's packing (phase 3) follows the
  kernel's layout.
- **The drain is the cost.**  It holds 6.2 of the 8.6 k extra LUTs (40-bit sums and
  rounding, eight columns a cycle, the parameter RAM), with levers listed in the kernel
  doc.
- **ConvKernel's 8-bit drain will need the same requantizer and parameter path.**  The
  shape found here (the bias add, then the rounding bias `2^(s−1) − 1 + acc[s]` and an
  arithmetic shift) is its starting point.

### 10.3 ConvKernel8: the plan

The maintainer's decision fixes the grid at 512 MAC/cycle, today's shape: 2 pixels × 16
output × 16 input channels, 32 chains of 16 DSP48E2.  So the gains are bandwidth (half
the bytes per pixel and weight: the x-path-bound depthwise convs and stereo, the
weight-bound layers) and memory, not MACs.  `kernels/conv_i8_rtl/` is a fork of
`kernels/conv_rtl/` (modules `cv8_*`, top `ConvKernel8`), with MatmulKernel8's
choices.

**The datapath:**
- the int8 weight on the DSP's A port, sign-extended;
- the activation widened as it loads: `x' = x · 2^(7 − δ)`, or an int16 x unchanged
  (W8A16: the 16-bit first convs, Moonshine's conv1, Piper's W8A16 convs), into today's
  16-bit row buffer and line buffer;
- the patch lanes on the B port, as today;
- 40-bit accumulators: the URAM buffers 9 wide instead of 8, +2 URAM, paid by the int8
  weight cache's halved width.

**Layouts:**
- **x:** NCHW, int8 or int16.
  - The δ plane of a blocked x is one byte per (pixel, 32 channels), `[N][ceil(C/32)][H][W]`.
  - The x loader reads it per (input row, channel block) as a run of in_w bytes beside
    the channel rows; a 16-channel tile lies inside one block.
  - A padding register `xpad` (16-bit, in the widened domain): 0, or −128 · 2^7 for an
    offset (unsigned) tensor.
- **Weights:** int8, tile-major `[out_ch][ic_tiles][kh][kw][16]`, so a position is one
  16-byte beat.
  - Depthwise: `[out_ch][roundup(kh·kw, 16)]`.
  - The MatMul image keeps its formula with 1-byte elements, so the LLM weights stay
    shared with MatmulKernel8's GEMV.
- **Per-channel parameters** on the bias port: 8 bytes per output channel,
  `{int32 bias, uint8 shift}`, as MatmulKernel8's, and always read.  A depthwise conv's
  per-channel input exponent (`dwc`, §9.7) folds into its channel's shift.
- **y:** NCHW with the y channel pattern, int8 or int16.
  - **Step 2 adds blocked int8 outputs:**
    - along pixels: the attention's P·V, whose output channels are positions and whose
      pixels are the features of the merged tensor.  The o_proj input's δ plane
      `[T][H·HD/32]` is MatmulKernel8's A layout;
    - along channels: a conv that only convs read.  δ plane `[C/32][H][W]`; the drain
      then holds two m-tiles of a pixel.
  - Each blocked output is the producer's `block_round` on 32 accumulators at the
    channel's shift.

**Arithmetic:** `acc = bias + Σ x'·w` (40 bits, wrapping), `y = sat(rne(acc / 2^s))`
per output channel: `int8_spec.matmul` / `requant` over the im2col.

**Steps:**
1. The fork.
   - Its scope:
     - inputs int8 (static or blocked) and int16;
     - int8 weights and the parameter records;
     - static int8 / int16 outputs;
     - the padding value.
   - Its gates:
     - the C++ oracle on int8_spec's arithmetic;
     - fixtures from the Python spec (im2col + `matmul` / `requant`);
     - the Verilator gate, perf, OOC synthesis at 300 MHz.
2. Blocked outputs: along pixels (2a, done), then along channels (2b, done).

**Step 1, the design in detail** (`kernels/conv_i8_rtl`, done 2026-11-24, §10.2):
- **Registers.**  The int16 map stays, plus:
  - 0xE0 `fmt`: b1:0 x (0 int8 static, 1 int8 blocked, 2 int16), b2 y int16;
  - 0xE8 `xpad`;
  - 0xF0 / 0xF4 `d`, the δ plane.

  `bias` addresses the parameter records, which are always read; `has_bias` is ignored.
- **Sequencer.**  A sweep also carries `d_cbase = (ni · ceil(in_ch/32) + ct/2) · in_hw`.
- **x loader (`cv8_xload`).**
  - Runs count bytes.  A row's δ run is a 17th row buffer, and each column's δ shifts
    all 16 channels.
  - It emits 16-bit `x'` columns.
  - The line buffer and patch are unchanged, except that a tap outside the input takes
    `xpad` (a mux before the patch FIFO) and other masked lanes take 0.
- **Weights.**  A position is one 16-lane beat; there are no half tiles, so `pmw =
  n_pos · ic_tiles`.  Depthwise packs 16 positions to a beat.
- **Parameters (`cv8_bias`).**  The bias RAM holds 32-bit lanes for the seeds; the 6-bit
  shifts sit in a per-m-tile RAM for the drain.
- **Engine.**
  - Weight-cache lanes are 8 bits.
  - Seeds are the sign-extended bias (no `<< 8`).
  - Accumulators are 40-bit lanes (640-bit words).
  - MAC chains: an 8-bit weight on A, the 16-bit patch on B, P kept at 40 bits.
- **Drain.**
  - Eight channels a cycle: rne by the channel's shift, saturated to int8 or int16.
  - A byte transposer of 16 banks × 8 bits at `{buf, channel, word}`.  Byte b of
    channel m1's run is in bank `(m1 + b) mod 16` for int8 and `(2·(m1 mod 8) + b) mod
    16` for int16, so both the fill's eight channels and the emitter's 16 bytes are
    conflict-free.
  - The emitter rotates bytes onto the run's byte alignment.
  - The y writer works in byte lanes.

**Step 2b, the design** (y blocked along channels: a CNN conv that only convs read):
- **Registers:** fmt b4 (b3 and b4 exclusive; int8 dense y, no y pattern); the δ plane
  at dy, `[N][ceil(C/32)][H][W]`, as ConvKernel8's x reads it.
- **The fill's order.**  A block is 32 channels of a pixel, two m-tiles, so for each
  pair of m-tiles (2b, 2b + 1) and each segment the fill runs:
  1. a scan of tile 2b;
  2. a scan of tile 2b + 1, absent for a lone last tile;
  3. the output pass of tile 2b;
  4. the output pass of tile 2b + 1.
- **The scans.**  Each element's largest fitting d, at its own channel's shift.  The
  minimum over the valid lanes goes into a per-pixel LUTRAM `pm[bank][p]` (read-modify-
  write at the requantizer's last stage; a two-cycle pixel's second half reads the
  first's write).  The output passes round at `s_c − pm[p]`.
- **The δ run.**  After the pair's second output pass the emitter writes the segment's
  per-pixel bytes, len of them, at `dy + (ni · nb + b) · out_hw + pixel`.
- **Two pm banks** alternate by segment.  A scan waits until the emitter has written its
  bank's previous δ run.

**Step 2, the cost.**  A blocked y reads each segment twice, so it adds up to a second
drain: +2.5 % (3×3, 256 ch, 7²) to +59 % (1×1, 32 ch, 56², drain-bound) along channels,
+6 to +80 % for the P·V along pixels (CONV_I8_RTL_KERNEL §Performance).  The scheduler
prices it per layer; a follow-up can scan 16 channels a cycle (a floor shift and the
comparisons, no rounding), which halves it for the two-cycle pixels.

Then the rest of phase 2:
- VectorOP / PoolingKernel at 16 int8 lanes with exponent pre-shifts (§10.4);
- the row-ops unit's int8 / blocked outputs;
- the softmax unit's blocked P.

### 10.4 VectorOPKernel8 and PoolingKernel8

**Decided (2026-11-24, the maintainer):**
- **Separate copies,** `kernels/vectorop_i8_rtl` and `kernels/pool_i8_rtl`, as
  MatmulKernel8 / ConvKernel8.  The 8-bit bitstream replaces the int16 kernels, so each
  copy keeps every int16 mode (the Q8.8 ALU, activations, softmax; every pool mode) and
  adds int8 modes; the production kernels stay untouched.
- **The CNN int8 path first.**  The LLMs, BERT, the VLM and Piper keep VectorOP's
  arithmetic at int16 and need its outputs written as int8 blocks (P, GELU into a
  linear); only the CNNs (`onnx_i8`) need int8 operands and arithmetic in VectorOP and
  Pool.  The block writer comes after.

**What the CNNs need** (`onnx_i8`: the exact function of the exact operands, rne into the
output's format):
- VectorOP: Add (+ a fused Relu / Clip), Relu, Clip, a channel scale (Mul), SiLU; static,
  offset (post-ReLU) and, under `i8bv` / `i8ba`, channel-blocked operands and outputs.
- Pool: MaxPool (exact, the exponent shared), AveragePool / GlobalAveragePool (the exact
  mean, rne).

**Step 1, VectorOPKernel8's int8 element-wise ops (done 2026-11-24).**
- **The spec:** `int8_spec.vop8`: each operand (signed, or offset u = q + 128) shifted
  left by its pre-shift onto the finer grid (`vop8_shifts`, ≤ 15 bits apart), the exact
  ADD / SUB / MUL or a alone, a clamp (Relu, Relu6, Clip), rne by the output's shift
  (signed: a coarser or a finer grid), saturation to int8 or to [0, 255] as u − 128.
  Checked against exact rational rounding on 3 000 random configurations.
- **The hardware:** a 16-lane, 10-stage pipeline beside the Q8.8 ALU in `vo8_compute`;
  the clamp's `min(max(v, lo), hi)` as one select through a job constant `min(lo, hi)`;
  the rounding term a job constant; the output's tail bytes zeroed every `nw`-th word.
  Registers fmt / shift / clip_lo / clip_hi at 0x84–0x9C (8 address bits).

**The area budget.**  The 8-bit kernels so far add about 28.5 k LUT over the int16
ones (MatmulKernel8 +8.6 k, ConvKernel8 +10.1 k, VectorOPKernel8 +9.8 k: its 16 int8
lanes at about 600 LUT each).  The production design is 87.0 k of 117.1 k LUT (74 %), and
a build placed at 97.7 k did not route.  As they stand the 8-bit kernels would take the
design to about 115 k, so the 8-bit bitstream needs an area pass before its block design
(the drains' requantizers, VectorOPKernel8's lanes, the int16 modes the 8-bit build can
drop).

**Next:**
1. **PoolingKernel8:** MaxPool and the exact average on int8 (static or offset): done,
   §10.8.
2. Channel-blocked operands (the δ plane read beside each channel plane) and outputs
   (two passes over a group of 32 planes, as ConvKernel8's scan): `i8bv` / `i8ba`.
3. SiLU on int8 inputs, exact into int8 or blocks (YOLO's `i8ba`).
4. The block writer: VectorOP's int16 results — softmax P (2^-14 → base 2^-6),
   GELU into a linear — as int8 blocks of 32 contiguous elements.

### 10.5 The area pass

**The budget.**  The production design (`b4e63457057a`) places 87.0 k of 117.1 k LUT: the
kernels in context are RowOpsKernel 27.2 k, MatmulKernel 14.1 k, ConvKernel 13.7 k,
PoolingKernel 10.7 k and VectorOPKernel 9.6 k; the interconnects and the camera's capture
path take the remaining 11.7 k.  Their out-of-context figures match within 0.1 k, so the
8-bit kernels' OOC deltas carry over.  Designs up to 91.8 k have routed here; one placed
at 97.7 k did not.  Before the pass the 8-bit kernels added about 28.5 k (about 115 k
in all).

**Where it went** (synthesis listings of each drain, LUT cells grouped by the register
they feed):
- ConvKernel8's drain: the scan's fit comparisons 3.4 k (sixteen 42-bit compares a
  lane), the saturation's compares 1.1 k, the 42-bit shifter 1.1 k;
- MatmulKernel8's drain: the rounding add 0.9 k, the GEMV tap tree and column select
  1.0 k, the shifter 0.5 k, the output FIFO 0.5 k, the column parameters' half select
  0.3 k;
- VectorOPKernel8's int8 lanes: 600 LUT each (34-bit clamp, rounding and both shifts,
  the products in LUTs).

**Step 1 (done 2026-11-24):**
- **The requantizers** (ConvKernel8, MatmulKernel8): the shifter keeps 16 bits; `u =
  L(b) + s` (the biased value's leading sign bits plus the shift) gives every "fits in n
  bits" test as a 7-bit compare: the saturation, and ConvKernel8's scan fits (`t >>>
  (7 − d) ∈ [−257, 254]`: `u ≥ 26 + d` and a 10-bit window).  Both blocked modes AND the
  same fit masks.
- **VectorOPKernel8's lanes:** an output finer than the operands comes from the
  pre-shifts (`vop8_shifts` on the grid `max(fa, fb, fo)`), so the output shift only goes
  right; v is 25 bits and the clamp's bounds saturate to it; the products in DSPs (+16).

**Step 2 (done 2026-11-24, the maintainer's choice of the kernel-internal cuts and the
unused int16 modes):**
- **VectorOPKernel8 at 8 int8 lanes:** a word's two halves on two cycles, the int8 mode
  at the Q8.8 mode's element rate (half the bytes).
- **No DIV in VectorOPKernel8:** the shipped libraries' kernel calls (the performance
  model's `shipped` cases of `b4e63457057a`, 13 models) use VectorOP's ADD (+ Relu,
  GELU, GELU tanh), SUB, MUL (+ GELU, GELU tanh), Relu, Relu6 and both softmax modes;
  the stereo, YOLO and V-JEPA 2 demos add LeakyReLU, SiLU and GELU.  None divides, so
  the 8-bit platform's scheduler must keep a Div on the host (phase 3).  Pool's calls
  are max and average only: Lp is not needed in PoolingKernel8.
- **MatmulKernel8's drain at four columns a request:** GEMV unchanged, GEMMs whose
  drain shows 3–16 % slower (K 64 the most).

| kernel | first cut | step 1 | step 2 | int16 |
|---|---:|---:|---:|---:|
| MatmulKernel8 | 22.6 k | 21.9 k | 20.6 k | 14.0 k |
| ConvKernel8 | 23.8 k | 20.6 k | 20.6 k | 13.7 k |
| VectorOPKernel8 | 19.4 k | 15.3 k | 11.9 k | 9.6 k |
| the 8-bit kernels over the int16 ones | +28.5 k | +20.5 k | +15.8 k | |

With the production design's other blocks that is about 102.8 k LUT, still about 11 k over
what has routed, before PoolingKernel8 and the row-ops unit's int8 outputs.

**Step 3 (done 2026-11-24):** both requantizers round the floor with a guard bit and a
sticky bit (the value's trailing zeros) instead of a 42-bit rounding mask and a
three-input add; ConvKernel8 takes its pixel masks' top bit before the δ word's
rotation.  ConvKernel8 20.6 → 20.0 k, MatmulKernel8 20.6 → 20.5 k: +15.1 k over the
int16 kernels, about 102 k in all.  The cuts left inside these kernels are a few hundred
LUTs each (MatmulKernel8's tap tree into DSPs, about 0.5 k and a pipeline stage), so the
last 10 k must come from elsewhere.

**The remaining levers:**
- the rest of the 8-bit kernels' extra area: ConvKernel8 +6.9 k (the drain 4.3 k over
  the int16 one: the transposer's and emitter's δ paths, the block shifts, the pixel
  masks; the 32-bit biases), MatmulKernel8 +6.6 k (the 40-bit accumulators' LUTRAM
  1.4 k, the A writers 1.0 k, the drain 3.3 k);
- the camera's capture path (about 7 k) out of the 8-bit bitstream;
- an area pass on RowOpsKernel (27.2 k, the largest kernel).

### 10.6 Packed pairs and the block shift on the sums (ConvKernel8)

**Decided (2026-11-24, the maintainer):** §5.1's two int8 MACs per DSP48E2 and §5.2's
block shift applied to each 16-term sum, instead of §10.3's widened `x' = x · 2^(7 − δ)`
with one MAC per DSP.  The arithmetic is int8_spec's as before (the block sum entering
the accumulator shifted is how the spec defines it), so the fixtures, the oracle and the
random gate carry over unchanged.

**The grid stays at 512 MAC/cycle, now on 256 chain DSPs.**  §5.1's 1024 MAC/cycle (2
pixels × 32 channels) does not fit the device's memories:
- the accumulator buffers would carry 32 channels a pixel word: 1 280 bits, 18 more
  URAM, where the production design already places 57 of 64;
- the weight cache's read width doubles: 16 more BRAM tiles, of which 8 are free (136 of
  144 placed).

So 1024 needs the accumulator storage rethought first (narrower sums, or one buffer
pair shared by depth).  The packed 512 is the step that does fit.

**The datapath** (`cv8_mac_chain`, CONV_I8_RTL_KERNEL §Architecture):
- **The chain:** 16 chains (2 pixels × 8 channel pairs) of 16 DSPs.  DSP l multiplies the
  patch lane (B, 9 bits) by `w1 · 2^19 + w0`, built by its pre-adder from `w0` on A and
  `w1 · 2^19` on D (no packed storage: the weight cache is unchanged, two channels'
  RAMs feed a column).  With weights in [−127, 127] and lanes in [−128, 128] both
  16-term sums fit the 19-bit field (`int8_spec.unpack`).
- **Two accumulating DSPs per chain:**
  - the fields come apart in their pre-adders: `S0 = sext(P[18:0])`, `S1 = P[37:19] +
    P[18]`;
  - the multiplier takes the one-hot `2^code` of the pixel's shift (B);
  - C takes the seed, its register's reset zeroing it unless the pixel seeds now;
  - W = P sums the window's instants (the unpacked chain's DSP 15 did that).
  The split, the shift and the accumulation cost no fabric logic: §5.1's worry about
  field extraction in LUTs does not arise.
- **The shift code** (4 bits per pixel) rides the patch beat: `7 − δ` from the column's δ,
  which the line buffer keeps beside lane 0; 7 for a static x and for padding.
- **The seeds** are read from the control delay line 20 cycles after the issue, so they
  meet the accumulating DSPs at E + 20; the store hazard's bound loosens accordingly
  (58 of the 80 instants of `HAZ`).
- **W8A16** (an int16 x): two sweeps per channel tile.  `x = 256 · hi + lo` with
  `lo = sext(x[7:0])` and `hi = x[15:8] + x[7]` in [−128, 128], which keeps the field
  bound.  The high sweep enters at code 8, the low one at code 0, seeded from the first.
  It reads the rows and weights twice and runs at half the MAC rate: 1.66–1.88× the
  cycles of §10.3's kernel (the stems, Piper's W8A16 flow convs, Moonshine's conv1),
  the price §9.7 named.
- **`xpad`:** an int8 x pads with a byte · 2^7, as the contract said (0, or −128 · 2^7
  for an offset x); an int16 x with any value, split as its lanes are.

**Results** (2026-11-24, `kernels/conv_i8_rtl`):
- bit-exact: the 28 fixtures, 2 800 random jobs (random, slow and fast timing, random
  reset state) and the DSP48E2 check (199 899 cycles, the packed chain and its
  accumulating DSPs against the unisim primitives and a scalar model);
- int8 jobs at the same cycles (+4, the accumulating DSPs' latency);
- out of context 300 MHz, WNS +0.020 ns.

| | §10.3 + area pass | packed | change |
|---|---:|---:|---:|
| LUT | 20.0 k | 19.5 k | −0.5 k (the patch FIFO and replay file at 296 bits a beat, no widening) |
| FF | 38.0 k | 29.8 k | −8.2 k (9-bit patch lanes to 8 grid columns instead of 16-bit ones to 16) |
| DSP48E2 | 518 | 294 | −224 |
| BRAM tiles / URAM | 46 / 50 | 44.5 / 50 | the column FIFO narrower |

**What it does not change:** the LUT budget.  The 8-bit kernels' extra LUTs are the
requantizers and the blocked-output writers (§10.5), which packing does not touch; the
8-bit kernels now add +14.6 k LUT over the int16 ones (about 101.6 k in all).  It frees
224 DSPs and 8 k FF, and the weight cache's RAMs could now merge two channels into a
64-bit word (16 fewer URAM).

**MatmulKernel8** is not packed yet.  Its MACs accumulate one product per DSP and cycle
into the LUTRAM accumulators (the k loop is the accumulator loop), so there is no 16-term
sum to shift.  Packing two panel rows per DSP would need a field split, a shift and two
40-bit adds in the fabric per DSP and cycle, unless the lane is rebuilt as a cascade
along k as ConvKernel8's.  Its GEMMs mostly run on ConvKernel (`--matmul-on-conv`), and
its GEMV is port-bound at 32 MAC/cycle either way.

### 10.7 Closing the LUT gap

After §10.6 the 8-bit kernels in place of the int16 ones put the design at about 101.5 k
LUT, against the 91.8 k that has routed here (a build placed at 97.7 k did not).  The
kernels' own logic had been cut by §10.5; what remained were memories in LUTs, which the
8-bit design can now hold in block RAM (ConvKernel8 and MatmulKernel8 freed about 24
tiles of the production design's 142), and the camera's capture path.

**Decided (2026-11-24, the maintainer):**
- **The MIPI capture path stays out of the 8-bit bitstream** (`cap_csi`, `cap_fb`,
  `cap_smc`, `cap_fifo`, `cap_iic`: 7.4 k LUT, 10.0 k FF, 6 BRAM tiles, 1 URAM in
  `b4e63457057a`).  The 8-bit block design is built without `bd_mipi_capture.tcl`;
  `demo/camera` (the AR1335) stays on the int16 bitstream.
- **RowOpsKernel8, a copy of the RTL RowOpsKernel, now** (`kernels/rowops_i8_rtl`,
  modules `ro8_*`, [ROWOPS_I8_RTL_KERNEL](../kernels/ROWOPS_I8_RTL_KERNEL.md)).  The
  production RowOpsKernel cannot take more block RAM (the production design places 142
  of 144 tiles), and the 8-bit build needs its own copy anyway for NORM / MULACT / COPY's
  int8 outputs (§10.4).

**The changes:**
- **TRANSPOSE's tile buffer** (RowOpsKernel8): eight 1024 × 16 block RAMs in a skewed
  layout instead of eight 128-bit LUTRAMs.  Element d of row r lives in bank
  `(r + d) mod 8`, so a loaded word writes one element into every bank and a granule
  reads one from every bank.
  - `ro8_xpose` 4.7 → 1.6 k LUT, +4 BRAM tiles.
  - The same cycles, but tiles with one-word rows (L ≤ 8), whose emit waits one cycle.
  - October's estimate (AREA_PLAN §6.1: "−2 k LUTRAM for 4 more BRAM tiles") assumed
    this layout; a bank per row would have taken 16 tiles for its 128-bit writes.
- **NORM's `P1 · G`** (RowOpsKernel8) in three register stages instead of two: with the
  tile buffer in block RAM, Vivado's one-cycle sum of the cascaded partial products
  missed 300 MHz by 0.21 ns.  A NORM job takes one more cycle.
- **ConvKernel8's biases** (16 × 32 bits a word, 80 m-tiles) in eight 64 × 128 block RAMs
  instead of LUTRAM banks, read at the same latency: 19.5 → 18.2 k LUT, +8 BRAM tiles.

**Results** (out of context at 3.333 ns, 2026-11-24):
- RowOpsKernel8: 24.4 k LUT, 22.1 k FF, 10 BRAM tiles, 9 URAM, 125 DSP.  WNS −0.003 ns on
  the RTL RowOpsKernel's own worst path: a sigmoid table's URAM read into a register that
  optimisation moves out of the URAM, at +0.002 ns in the int16 kernel.  It has ~0.7 ns
  to spare at the block design's 4 ns.
- ConvKernel8: 18.2 k LUT, 30.4 k FF, 52.5 BRAM tiles, WNS +0.023 ns.
- Both bit-exact: the RowOps fixtures + 4 135 random jobs and chains; the ConvKernel8
  fixtures + 3 600 random jobs.
- **A bench fault on the way.**  The ConvKernel8 bench's new int8 `xpad` draw went through
  an unsigned helper and drew bytes outside [−128, 127], which overflow the packed pair's
  field: 1 of 800 jobs failed, out of the contract.  The draw is fixed, and the kernel
  takes the byte from `xpad[14:7]`, so no register value can break the field.

**The 8-bit design's budget** (the production design's blocks, the 8-bit kernels' out-of-
context figures in place of the int16 ones):

| | LUT | BRAM tiles | URAM | DSP |
|---|---:|---:|---:|---:|
| production `b4e63457057a` | 87.0 k | 142 | 58 | 845 |
| ConvKernel8 for ConvKernel | +4.5 k | −7.5 | +2 | −224 |
| MatmulKernel8 for MatmulKernel | +6.4 k | −16 | 0 | +8 |
| VectorOPKernel8 for VectorOPKernel | +2.3 k | 0 | 0 | +8 |
| RowOpsKernel8 for RowOpsKernel | −2.8 k | +4 | 0 | 0 |
| the capture path out | −7.4 k | −6 | −1 | 0 |
| **the 8-bit design** | **≈ 90.0 k** | **116.5 of 144** | **59 of 64** | **637 of 1 248** |

That is within what has routed, before PoolingKernel8 and the int8 outputs of the
row-ops unit and VectorOPKernel8 (§10.4), which must fit in the remaining ~2 k.  More
room, if needed:
- the sigmoid / rsqrt tables or MatmulKernel8's LUTRAM accumulators;
- the 600 free DSPs, for the drains' wide adds;
- 27 free BRAM tiles.

### 10.8 PoolingKernel8

**The maintainer's choice (2026-11-24):** after §10.7, PoolingKernel8, as a copy
(`kernels/pool_i8_rtl`, modules `pl8_*`, VLNV `xilinx.com:hls:PoolingKernel8:1.0`) of the
RTL PoolingKernel with its MAX and AVG on Q8.8 and an int8 mode.  Lp is left out (§10.5).

**The specification** (`int8_spec.pool8`, the CNN study's `onnx_i8` pooling):
- MaxPool exact: the output keeps the input's exponent;
- AveragePool / GlobalAveragePool: `rne(S · 2^sh / d)` of the in-bounds taps' sum
  (`pool8_div`), sh the output's exponent minus the input's (|sh| ≤ 8);
- static or offset (`u − 128`) tensors in and out.

The kernel divides as `pool8_div_hw`:
1. a reciprocal estimate, `q0 = (S · ceil(2^25 / d)) >> (25 − sh)`, which is within one
   of the floor for |S| < 2^14;
2. the remainder brought into [0, den) by one step;
3. rne from 2r against den.

`test_int8_spec.py` checks it equals the exact rne for every window sum of up to 49
signed or offset bytes, every d from 1 to 49 and every sh from −8 to 8.  It also checks
`pool8` against the float computation, as `scripts/gen_fixtures.py` does for every
fixture.

**The hardware** (POOL_I8_RTL_KERNEL §Architecture): the Q8.8 datapath carries the
int8 values as 16-bit lanes.
- **The loader** reads an int8 run's bytes and an expander makes each DDR word two
  line-buffer words, so the emitter and the reducer's accumulation are unchanged.
- **The finaliser** has the int8 MAX and the division: two DSPs a lane, 10 stages.
- **The writer's drain** packs an int8 word from two row-buffer reads, at the Q8.8
  element rate.

**Results** (2026-11-25):
- bit-exact: the Q8.8 fixtures (but Lp's) against the C++ model, the 35 int8 fixtures,
  3 100 random jobs (half int8) at every timing and with random reset state;
- the int8 mode at the Q8.8 cycles on half the bytes;
- out of context 300 MHz (WNS +0.059 ns): 10.8 k LUT, 10.8 k FF, 3 BRAM tiles, 11 DSP,
  against the RTL PoolingKernel's 10.7 k LUT and 29 DSP.

The 8-bit design's budget (§10.7) becomes about 90.2 k LUT, 116.5 BRAM tiles, 59 URAM
and 619 DSP.  Left for phase 2 are the int8 outputs of the row-ops unit and VectorOPKernel8,
and the channel-blocked operands (§10.4), within the remaining ~1.6 k LUT.

### 10.9 The 8-bit LLM dataflow (design, 2026-11-25)

**Why now.**  The row-ops unit's int8 outputs (§10.4) depend on how the LLM linears run on
the 8-bit kernels, which §10.1 – §10.3 left open for the prefill.  The maintainer's choice:
settle the dataflow before building the outputs.

**What each 8-bit kernel accepts** (§10.1, §10.3, §10.6):

| kernel | the activation side | the weight side | the output |
|---|---|---|---|
| MatmulKernel8 | A: int8 static, int8 blocked along k (δ plane `[T][K/32]`), or int16 (W8A16) | B int8, per-column {bias, shift} | C int8 or int16, row-major |
| ConvKernel8 | x: int8 static, int8 blocked along channels (δ `[C/32][pixels]`), or int16 (two sweeps, half rate) | int8 [−127, 127], per-output-channel {bias, shift} | y int8 / int16, or blocked along pixels (b3) or channels (b4) |

**How the int16 build maps the Llama graph today:**
- **Decode** (one token): the linears on MatmulKernel's GEMV (B in ConvKernel's image);
  RMSNorm, the residual adds, SiLU · up and RoPE on the row-ops unit; q·Kᵀ and P·V on
  ConvKernel over the caches.
- **Prefill and the vision encoder** (T tokens): the linears as MatMuls on ConvKernel
  with swapped roles ([INFERENCE_SCHEDULER](../scheduler/INFERENCE_SCHEDULER.md) §MatMul on
  ConvKernel):
  - the activation X `[T][K]` is the conv **weight** (out_ch = tokens);
  - the LLM weight is x (its image, shared with the GEMV);
  - the output is `[T][N]`, token rows the row-ops unit reads next.

**The study's definition of a blocked input** (`llm_study.Model.lin8`): the producer
(RMSNorm, SiLU · up) writes int16 at e16 = f8 + 8 (`I8Cal`'s exponent), and the linear's A
is `block_round` of that int16 at the base f8.  So reading the int16 directly (W8A16,
`int8_spec.matmul_w8a16`) is never less precise than the blocks; the blocks only save A's
bytes.

**Decode linears: W8A16 on MatmulKernel8's GEMV.**
- A is one row: an int16 A costs K more bytes against the linear's K · N weight bytes
  (0.2 % at N = 576).  The GEMV stays bound by the weight port (32 MAC/cycle).
- Nothing changes in the row-ops unit: NORM and MULACT keep writing int16, at `I8Cal`'s e16.
- The study's policy `i8a16` generalises `i8hw` from the LM head to every linear.  It
  measures +0.61 % on 135M and +0.42 % on 360M, against the blocked inputs' +0.83 % and
  +0.72 % (below).

**Prefill linears: the options.**
- P1, MatmulKernel8 GEMM, W8A16 (or blocked A):
  - the study's arithmetic;
  - 128 MAC/cycle against ConvKernel's 512 today, so the linears take 4× as long.  For
    SmolLM2-135M's 200-token prompt (~107 M parameters in its linears) that is ~21 G MAC:
    0.16 s at 512 MAC/cycle and 250 MHz, 0.66 s at 128.  SmolVLM's vision encoder
    (1 024 tokens, ~90 G MAC) goes ~0.7 → ~2.8 s.
- P2, ConvKernel8 with swapped roles, as today:
  - 512 MAC/cycle.  The activation becomes int8 conv weights: [−127, 127], **one exponent
    per token** (the per-output-channel shift).  The LLM weight's per-feature exponent
    rides x's δ, so a linear's feature exponents (less the output's) must lie within 7 of
    each other (else the finest are encoded coarser, or the linear splits).
  - Per-token scales scored +3.8 % against blocks (§6, `Per-token scales`); P2 itself
    measures +4.6 % (below).  **Rejected.**
- P3, ConvKernel8 unswapped:
  - the native formats: x = Xᵀ blocked along channels, the weights per feature;
  - but the residual stream would be feature-major `[K][T]` and every row op works on
    token rows, so a transpose around every linear.  Not pursued.
- **P4, ConvKernel8 with swapped roles and int16 conv weights** (the x16 mode's mirror):
  - **The split.**  The activation's int16 (at its class's exponent, as the producers
    write it today) becomes two byte planes: hi = (x + 128) >> 8 and lo = x − 256 · hi,
    both in [−128, 127].  x must be ≤ 32 639 (hi ≤ 127, the D port's w1 · 2^19 within 27
    bits), so the producer saturates there.
  - **Two sweeps per channel tile over the same patch:** lo with the pixel's code 7 − δ,
    hi with 15 − δ.
  - **The packing still holds.**  The patch lanes are the LLM's int8 weights, in
    [−127, 127], so a field's 16 products stay within ±260 096 < 2^18 with a conv weight
    of −128, and FIELD = 19 holds.  The code stays 4 bits (SCW); its one-hot grows from 9
    to 16 bits (SHW; 2^15 fits the DSP's 18-bit B).
  - **The weight cache** can keep both planes as two positions per tap: a MatMul's
    1 × kw kernel (kw ≤ 7) takes at most 14 of a tile's 64.
  - **The arithmetic is `i8a16`'s exactly** where a linear's spread of fw − f_out fits
    δ (≤ 7): the exact sum S · 2^(7 − δ) in the accumulator, one rne to int16 at the
    output's exponent.  The spreads fit with no margin:
    - SmolLM2-135M's widest is 7, in layer 2's down_proj;
    - SmolLM2-360M's widest is 7, in two down_projs (layers 3 and 13);
    - SmolVLM's vision encoder's widest is 7, in layer 5's fc2;
    - a wider linear would take P2's clamp (its finest columns encoded coarser).  The accumulator holds up to
    7 bits more than the study's (the 2^(7 − δ)); `i8a16`'s peaks leave at least 14.8 of
    its 40 bits free, so it cannot wrap.
  - **Speed:** 256 MAC/cycle, so the linears take 2× today's: 135M's 200-token prompt
    0.16 → 0.33 s, SmolVLM's vision ~0.7 → ~1.4 s.
  - **Nothing changes outside ConvKernel8:** the producers keep writing int16 (no block
    writer, no per-row maximum), and the scheduler's swapped-roles mapping stays.

**The study (2026-11-25).**  `llm_study.py study`:
- the fine-tuned SmolLM2-135M of §9.5 (`ckpt_qat8`), 12 windows, recalibrated;
- base policy `pow2+sink+p12+vsmx+rowops+drope`;
- Δ against the original float 18.156 as in §9.5.  The `i8ob` rows are §9.5's.

| | ppl | Δ | top-1 held-out | KL held-out | identical answers |
|---|---:|---:|---:|---:|---:|
| `…+i8ob` (blocked inputs, everything 8-bit) | 18.307 | +0.83 % | 0.930 | 0.013 | 2/12 |
| `…+i8ob+i8hw` (the LM head W8A16) | 18.270 | +0.63 % | 0.936 | 0.011 | 2/12 |
| **`…+i8a16` (every linear W8A16: decode, and prefill by P1 or P4)** | **18.267** | **+0.61 %** | **0.945** | **0.010** | **4/12** |
| `…+i8pt` (P2: prefill per token, decode W8A16) | 18.985 | +4.6 % | 0.877 | 0.046 | 2/12 |

The fine-tuned SmolLM2-360M of §9.9 (`ckpt360_qat8`), likewise (Δ against the original
float 13.798; the `i8ob` rows are §9.9's):

| | ppl | Δ | top-1 held-out | KL held-out | identical answers |
|---|---:|---:|---:|---:|---:|
| `…+i8ob` | 13.897 | +0.72 % | 0.931 | 0.015 | 2/12 |
| `…+i8ob+i8hw` | 13.878 | +0.58 % | 0.936 | 0.013 | 5/12 |
| **`…+i8a16`** | **13.856** | **+0.42 %** | **0.937** | **0.014** | **4/12** |

- **W8A16 linears** beat the best blocked policy on ppl on both models.  On 135M they are
  also better on top-1 and KL; on 360M about level.  The int16 inputs cost nothing in the
  arithmetic.
- **P2's loss is the rounding of each token's row to int8 at one exponent.**  The
  feature-exponent constraint costs nothing on 135M:
  - the widest spread of fw − f_out in any linear is exactly 7 (layer 2's down_proj);
  - the ablation without the clamp (`i8pta`) gives the same numbers to the last digit.
- **SmoothQuant-style smoothing [19]** is the usual remedy for per-token loss.  It would
  still leave P2 with a per-row maximum in every producer (NORM, MULACT, P·V), against
  P4's one kernel mode.

**Decision (2026-11-25, the maintainer): P1.**
- **Decode:** W8A16 on MatmulKernel8's GEMV.
- **Prefill and the vision encoders:** W8A16 on MatmulKernel8's GEMM.
- **The arithmetic** is the study's `i8a16` throughout, with no new RTL.
- **The cost:** the prefill linears take 4× as long as today's.
- **P4** (2× faster, one ConvKernel8 mode) stays on record as the lever if the prefill
  time matters.

**Conv-only, considered and declined (2026-11-25).**  Dropping MatmulKernel8 would free
about 20.5 k LUT, 22 BRAM tiles and 146 DSP.  ConvKernel8 would then need:
- P4 for the prefill;
- a second x read port, so the decode GEMV keeps 32 MAC/cycle.  In swapped roles each
  weight byte is used once, so one port gives 16;
- the scheduler's padding of the shapes its MatMul lowering rejects.

The maintainer kept MatmulKernel8 and P1.

**The attention** (§9.2 – §9.3, both modes; corrected in §11.4 step 3):
- K / V caches static int8 per KV head (ROPE / COPY into the caches; prefill's TRANSPOSE
  into the q·Kᵀ image needs byte granules);
- q·Kᵀ keeps the int16 roles on ConvKernel8: the K cache rows are the conv weights, q
  (ROPE's int8 output) the image;
- P·V: in the int16 design P is the conv weight, which ConvKernel8 takes only as int8
  per query row.  It becomes W8A16 on MatmulKernel8 instead: the softmax's int16 P times
  the int8 V cache (no blocked P), C int16 for the W8A16 o_proj.

**What RowOpsKernel8 needs, whatever the prefill choice:**
1. **int8 static outputs:** the C kind 3 (`K_I8`), saturation to int8 instead of int16
   after the same rounding, the bytes packed 16 a word.  For ROPE (q, k) and COPY (V, and
   K's rows into the cache).
2. **TRANSPOSE on byte granules** (the int8 K image).
3. **No block writer:** the linears read int16 (W8A16 on MatmulKernel8, decode and prefill).  §5.2's
   block-maximum unit in the row-ops unit is only needed if a study shows blocked A beats
   W8A16 for the bandwidth it saves.  For these shapes it cannot, and `i8a16` already
   scores at least as well.

**Next:**
1. the row-ops int8 static outputs and byte TRANSPOSE (items 1–2): done, §10.10;
2. then P1's mapping in the scheduler: the prefill and vision MatMuls on MatmulKernel8's
   GEMM.

### 10.10 RowOpsKernel8's int8 outputs (2026-11-25)

**The maintainer's choice:** after §10.9, the row-ops unit's int8 outputs, before P1's
mapping.

**What the dataflow needs from the unit** (§10.9): q and k from ROPE and V from COPY
into the int8 caches, and TRANSPOSE of the int8 K rows into q·Kᵀ's image.  The linears
read int16, so NORM and MULACT keep their int16 outputs and no block writer is built.

**The C kind `K_I8` = 3** (op bits 9:8; `rowops_spec.K_I8`):
- **COPY, ADDX, MULACT, GATE and ROPE:** the op's own rounding at the exponent its
  shifts give, then `rowops_spec.sat8`, the int16 / int32 result saturated again to
  [−127, 127].  Saturations nest and ReLU commutes with them, so this is the value
  saturated once.  The range is symmetric because ConvKernel8's weights are (the K
  cache of q·Kᵀ).
- **TRANSPOSE with A = C = `K_I8`:** bytes, rows of L ≤ 1 024 and granules of R.
- **DEQUANT, NORM, FOLD:** outside the contract.

**The hardware** (ROWOPS_I8_RTL_KERNEL §The int8 outputs):
- **`ro8_stream` and `ro8_rope`:** saturate and pack four groups a word.
- **`ro8_xpose`:** keeps its int16 load and tile buffer: granule d takes byte d mod 2 of
  element d / 2, and the packer and strobes count bytes.

**For the study (phase 3).**  The study's attention (`llm_study.Model.attn8_head`) rounds q
and K to int8 from their int16 values.  The unit rounds ROPE's sum once, at the int8
exponent, and saturates to ±127.  V is the same both ways: the COPY rounds the int16
once, as the study does.  Phase 3 switches the study to the unit's arithmetic (q, k =
`sat8(rope(…, f8))`, the policy `i8r1`) and re-measures: no cost (§11.4, step 3).

**Results:**
- **Bit-exact:**
  - the RTL RowOpsKernel's fixtures and 19 int8 fixtures from `rowops_spec`
    (`kernels/rowops_i8_rtl/scripts/gen_fixtures.py`: the V cache's COPY with ties and
    saturation, ROPE at HD 16 / 64 / 128, MULACT, GATE, the K image and byte TRANSPOSE's
    edges);
  - 3 100 random jobs (int8 C a third to a half of each op's) and 500 random chains, at
    random, slow and fast timing.
- **The int16 jobs' cycles are unchanged** (the committed testbench on the new RTL).
- **Out of context at 300 MHz** (WNS +0.008 ns): 25.6 k LUT, against 24.4 k before.

**The 8-bit design's budget** (§10.7) becomes about **91.4 k LUT**, against the 91.8 k
that has routed here.  BRAM, URAM and DSP are unchanged (116.5 tiles, 59, 619).

Still to come in phase 2, all needing LUTs beyond that margin, from §10.7's levers:
- VectorOPKernel8's int8 P for P·V;
- the channel-blocked CNN operands;
- SiLU on int8 (§10.4).

### 10.11 The 8-bit block design routes (2026-11-25)

**The maintainer's choice:** after §10.10, place and route the whole 8-bit design before
more RTL, so a routed figure replaces the out-of-context budget.

**How (an experiment, outside the repo and the hardware submodule).**
- **The design:** a clone of `hw/cormorant_hw_128` at `30c7106`, the production block
  design before the capture path (§10.7).
- **The kernels:** the five 8-bit kernels packaged under the int16 kernels' VLNVs at
  core revision 99.  `scripts/build.tcl`'s locked-IP upgrade swapped every cell (the
  register blocks are 64 KiB alike, the interfaces the same).
- **The flow:** production's implementation directives at the 250 MHz kernel clock.
- **Build time:** 53 min (synthesis 10, implementation and bitstream 41).

**Result: it routes and closes timing.**

| | the 8-bit design | production `b4e63457057a` |
|---|---:|---:|
| LUT | 92.0 k (78.6 %) | 87.0 k |
| FF | 101.4 k | – |
| BRAM tiles | 118.5 of 144 | 142 |
| URAM | 59 of 64 | 58 |
| DSP | 619 of 1 248 | 845 |
| WNS / WHS at 4 ns | **+0.093 / +0.010 ns** | +0.040 / +0.010 ns |
| on-chip power (vectorless estimate) | 7.76 W | 7.40 W |

- **Per kernel, routed:** ConvKernel8 18.3 k LUT, MatmulKernel8 20.5 k, PoolingKernel8
  10.8 k, RowOpsKernel8 26.2 k, VectorOPKernel8 11.9 k, the interconnects and
  SmartConnect 4.2 k.  Each is its out-of-context figure; RowOpsKernel8 is 0.6 k more.
- **The worst path is RowOpsKernel8's:** its A read FIFO (LUTRAM) into TRANSPOSE's
  block-RAM tile buffer, 3 logic levels, three quarters of it route.
- **Every net routed.**  Placement estimated congestion level 5, which the router
  resolved.

So 92.0 k LUT is now the largest design that has routed here, with more slack than
production's.  The remaining phase-2 items (§10.10) go beyond it, so each needs this run
again.

## 11. Phase 3 plan: the scheduler (2026-11-25)

**The gate** (§7): every library generated for the 8-bit platform, bit-exact on
`host_emu`.  No scheduler module uses `int8_spec` yet.

### 11.1 What the scheduler assumes today

1. **One element type per project.**
   - `Data_t` / `INFERENCE_BYTES_PER_ELEM` (`codegen/_header.py`), an element-unit DMA
     pool (`codegen/_core.py`), element-counted buffer APIs (`codegen/_buf_impl.py`).
   - `TensorInfo.dma` (`i32` / `f32`) can only make a tensor wider than `Data_t`.
2. **The driver calls are written by hand.**
   - About 175 literal `X<Kernel>_Set_*` calls in `codegen/_source.py`'s run helpers.
   - `kernels.KERNEL_REGISTRY` names the int16 drivers.
   - MatmulKernel8 has `d` at 0x7C, where the GEMV path writes `a_to_b`.
3. **`numeric.py`:**
   - the rank-1 weight encoding (`f_w = f_out + 8 − f_in`);
   - a 2-byte element check;
   - no exponents on VectorOP or Pool nodes.
4. **The kernels' arithmetic is int16:**
   - in the simulator (`codegen/_simulate.py`: floor, int16 saturation, 32-bit wrap);
   - in `llm_nodes._kernel_out`;
   - in the `host_emu` C models (`test/host_emu.py`, which has no Pool model).
5. **The platform is frozen at import.**
   - The five `_*_hw_config.py` constants are imported by value.
   - `"kv260"` is hard-coded in `perf_calls`, `perf_model`, `planning`, `rpu_policy`,
     `host_model` and `perf_calibrate`.
   - `perf_calls.FIELDS` has no format field.
6. **Q8.8 in the frontends and LLM nodes:**
   - `F = 8` (`graph_builder.py`, `stereo.py`);
   - int16 saturation literals and `int16_t` host C in the `*_nodes.py`;
   - `score_exp` / `pv_exp`.

### 11.2 The design

- **A second platform, `platforms/kv260_i8.json`**, selected by `AXI_PLATFORM` as today:
  - a `config: "i8"` key the resolvers accept, with the 8-bit bounds;
  - a registry of the 8-bit kernels (drivers `x…kernel8`, register words);
  - `perf_models/kv260_i8/`, `bitstream_config_kv260_i8.json`.
  - The int16 platform stays as it is, so every existing test keeps its meaning.
- **Storage:** `Data_t` stays int16 and int8 tensors get a narrow storage kind, `i8`.
  - An `i8` tensor takes `ceil(n / 2)` elements of the pool, its offsets in bytes.
  - Under W8A16 most activations stay int16 (norm, linear outputs).  Only the caches,
    q, P, the weights and the CNN activations are int8.
- **The kernels' arithmetic from `int8_spec`, in one place.**
  - The simulator and the nodes' references call it.
  - The `host_emu` models are ported from the testbenches' C++ oracles (`m8_ref.h`,
    `cv8_ref.h`, `vo8_ref.h`, `pl8_ref.h`, `rowops_ref.h`), which are bit-exact with
    `int8_spec`.
- **8-bit kernel nodes** (or 8-bit modes of the existing nodes) and run helpers per 8-bit
  driver:
  - parameter records (`{int32 bias, u8 shift}`);
  - δ planes beside blocked tensors;
  - the offset (`u − 128`) flags.
- **Weights:** `int8_spec.encode_weights` per output channel, and the 8-bit packing:
  MatmulKernel8's 64-column tiles, ConvKernel8's 16 byte-lanes.

### 11.3 Steps, each gated (simulation == `int8_spec`, `host_emu` == simulation)

1. **The platform and storage:** `kv260_i8.json`, the resolvers, the registry, the `i8`
   kind, the pool in bytes for it.
2. **One kernel at a time, on generated test models** (as `test/gen_*_models.py`):
   1. MatmulKernel8 (W8A16 GEMV and GEMM, int8 A static / blocked);
   2. ConvKernel8;
   3. VectorOPKernel8;
   4. PoolingKernel8 (a first `host_emu` Pool model);
   5. RowOpsKernel8 (`K_I8`).
3. **SmolLM2-135M, P1** (§10.9):
   - the study's policy `…+i8a16` with the attention as the unit computes it (§10.10);
   - its formats into the frontend;
   - `llm_sched_check` (study == simulation) and `llm_host_emu` (C == simulation).
   - P·V needs int8 P, which VectorOPKernel8 does not write yet (§10.10).  Either
     ConvKernel8's x16 mode takes P as int16 (no RTL, a study check), or the block
     writer is built first.
4. **The CNNs:** `onnx_i8`'s formats (static, blocked, offset, `o16`) into `axi.numeric`;
   LeNet, ResNet-18, MobileNets, YOLOv5n.  The static policy `i8` done (§11.7).
5. **The other models:** SmolVLM, BERT, Moonshine, Piper, LightStereo-S, V-JEPA 2,
   SmolVLA.
6. **The cost models:** the 8-bit kernels' cycles from their testbenches until the board's
   performance model (phase 4).

**The maintainer's choices (2026-11-25):** the narrow `i8` storage kind; kernel by kernel,
then SmolLM2-135M.

### 11.4 Progress

**Step 1, the platform and storage (2026-11-25): done.**
- **`platforms/kv260_i8.json`** (`"config": "i8"`; MatmulKernel8's 64-column tiles; the
  flags `vectorop.div`, `pool.lp`, `rowops.i8`) and **`src/platform_config.py`**, read
  at call time.
- **`kernels.KERNEL_REGISTRY` follows the platform:** the 8-bit drivers (`x<kernel>8`)
  under the same names, lanes and bases.  `test_kernels` checks both sets' register
  words against their driver generators: 36, 38, 60, 43 and 27 words, ConvKernel8's
  exactly the R5 recorder's 60.
- **The `dma: "i8"` kind:** one byte an element, `ceil(n / 2)` Data_t; only on the 8-bit
  platform.
- **CMake:** `synthesize_kv260_i8` packages the 8-bit IPs.
- **The perf-model, host-model and bitstream-config defaults follow the platform.**
- **Tests:** `test_platform_i8.py`; the scheduler suite 1 997 passed.

**Step 2.1, MatmulKernel8: W8A16 (2026-11-25).**  `src/matmul8.py`, what P1 needs for the
LLMs:
- **The arithmetic:** an int16 A at one exponent, int8 weights at a per-column
  exponent (`int8_spec.encode_weights`), int16 C at its per-column exponents.  The
  column records hold shift `e + f_w − f_out` (0–39) and no bias.
- **On the 8-bit platform every MatMul with a constant B runs there.**  The lowering
  onto ConvKernel is off.
- **The B layouts:**
  - the GEMV's (row-major or the image of kw 2 / 4 / 8);
  - MatmulKernel8's tiles of 64 columns;
  - written as int8 bytes through the int16 weight-image path (`bytes_as_data`).
- **The GEMV is chosen for up to 4 rows** (measured 31 against 16 MAC/cycle for one row,
  118 against 63 for four) until step 6's cost model.
- **The generated C:** `run_matmul8` / `run_matmul8_at` on the `xmatmulkernel8` driver.
- **The simulator** calls `int8_spec` (`matmul8.simulate`).
- **`host_emu`** has a MatmulKernel8 model ported from the testbench oracle `m8_ref.h`.
- **Tests:** `test_matmul8.py` (run under `AXI_PLATFORM=kv260_i8` in a subprocess):
  - the simulation equals `int8_spec` computed from the float weights;
  - the generated C on `host_emu` equals the simulation over 7 shapes and layouts
    (GEMV row-major and images, tiles, batches, ragged rows);
  - the records and the error cases.
- **Not yet:** int8 A (static, blocked with its δ plane) and int8 C, the CNN path's
  (step 4); constant Bs with batch dimensions; a bias.

**Step 2.2a, ConvKernel8: the W8A16 convolution (2026-11-25).**  `src/conv8.py`:
- **The arithmetic:** an int16 x at one exponent, int8 weights at a per-output-channel
  exponent, int16 y at its per-channel exponents (`chexp`).  The conv's bias is rounded
  to the accumulator's grid (`int8_spec.bias_raw`).  The records `{bias, shift}` take
  the bias tensor's place.
- **The weights** in ConvKernel8's layout (`[M][ceil(C/16)][kh][kw][16]`, depthwise
  `[M][roundup(kh·kw, 16)]`) as int8 bytes.
- **No depthwise channel slices on the 8-bit platform yet.**
- **The generated C:** `run_conv8` on the `xconvkernel8` driver.
- **The simulator** follows ConvKernel8's fixtures: im2col, then `int8_spec`.
- **`host_emu`:** a ConvKernel8 model ported from `cv8_ref.h`.  It covers int8 and int16
  x, xpad, the y channel pattern and int8 / int16 y; blocked y is not modelled yet.
- **A general fix:** the expected outputs of a tensor with per-channel exponents (`chexp`)
  are now encoded at those exponents.
- **Tests:** `test_conv8.py` (under `AXI_PLATFORM=kv260_i8`):
  - the simulation equals `int8_spec` (an independent im2col and `matmul_w8a16`);
  - the weight image equals ConvKernel8's fixture generator's;
  - the records and the error cases;
  - the generated C on `host_emu` equals the simulation: 3 × 3 with a bias, a channel
    tail, depthwise stride 2, 1 × 1, dilation 2 with a batch of 2.
- **Next, 2.2b** (below).

**Step 2.2b, int8 tensors end to end (2026-11-25).**  The `dma: "i8"` kind through the
whole flow:
- **Test harness.**  An int8 graph tensor is its bytes in Data_t words:
  - its `_SIZE` macro counts the words;
  - the C fill's word ramp is read by the simulator as little-endian int8 pairs;
  - expected outputs are packed the same way and compared byte by byte, so an odd
    count's pad byte (never written: the kernels' byte strobes) is not compared.
- **MatmulKernel8:** an int8 static A (`x · 2^7`, grid `e + 7 + f_w`) and int8 C
  (`[−128, 127]`).
- **ConvKernel8:** an int8 static x (xpad 0) and int8 y.
- **The run helpers take byte offsets**, and an int8 tensor with row gaps is refused.
- **A node runs on an 8-bit kernel by its `k8` flag**: fmt 0 (int8 in and out) is a
  valid format.
- **Tests:**
  - the simulation equals `int8_spec` for int8 A / x into int8 C / y;
  - `host_emu`: int8 A, int8 C, both with an odd byte count; int8 x → int8 y;
  - an int16 → int8 → int16 chain of two convs.
- **Not yet:** offset (unsigned) and blocked int8 tensors with their δ planes, the CNN
  path's (step 4).

**Step 2.3, VectorOPKernel8 (2026-11-25).**
- **The int16 modes.**  VectorOPKernel8 keeps every VectorOPKernel register and
  RowOpsKernel8's map is the same, so the generated int16 calls are the int16 kernels'.
  `kernels.rename_8bit` renames them to the 8-bit drivers (`XVectoropkernel8_*`,
  `XRowopskernel8_*`).  Every int16 VectorOP call sets fmt 0, guarded by the register's
  macro, so it is absent on the int16 platform.
- **Div is refused** on the 8-bit platform (`kernels.vectorop.div: false`).
- **The int8 mode** (`src/vectorop8.py`): Add, Sub, Mul, Relu and Relu6 on int8 tensors
  at one exponent each, with `int8_spec.vop8_shifts`.  A fused Relu / Relu6 is the clamp
  (the int8 mode ignores `act`).  It runs through `run_op8`, one contiguous run (no
  broadcasting yet).
- **`host_emu`:** the int16 VectorOP and RowOps models under the 8-bit names, and the
  int8 mode written from `int8_spec.vop8`: offsets, the clamp's 25-bit bounds, rne,
  saturation, the run's last word zero-padded.
- **Tests:** `test_vectorop8.py`:
  - the int16 element-wise ops, GELU, the softmax unit and the row-ops unit's
    LayerNorm under the 8-bit names;
  - Div refused;
  - the int8 mode's simulation equals the exact value rounded once (Add, Sub finer,
    Mul, Relu6);
  - `host_emu` on 6 int8 models, one mixing Q8.8 and int8 calls (the fmt reset);
  - the refusals.
- **Not yet:** offset tensors, broadcasting, the activation and softmax units on int8.

**Step 2.4, PoolingKernel8 (2026-11-25).**  `src/pool8.py`:
- **The Q8.8 MAX / AVG** are the int16 kernel's calls under the 8-bit driver's names
  (`rename_8bit` covers `XPoolingkernel` too), with fmt and shift reset to 0.
- **Lp is refused** (`kernels.pool.lp: false`).
- **The int8 mode:** a pool node on int8 tensors at one exponent each runs it
  (`int8_spec.pool8`) through `run_pool8`.  An int8 MaxPool keeps the input's exponent;
  an average's shift `f_out − f_in` is within ±8.
- **`host_emu`'s first pool model** (PoolingKernel8 only).  Its Q8.8 modes are the
  simulator's `_pool2d_ref`; its int8 mode is `pl8_ref.h`'s.
- **Tests:** `test_pool8.py`:
  - the int8 mode's simulation equals the float computation (the largest tap; the
    mean rounded half to even into the output's format);
  - `host_emu` on 4 Q8.8 pools (MaxPool, averages with padding counted or not, a
    global average) and 3 int8 pools (MaxPool, an average with shift 2, a global
    average with shift −1);
  - Lp and an int8 MaxPool changing the exponent refused.

**Step 2.5, RowOpsKernel8's int8 outputs (2026-11-25).**  The row-ops unit's int8 uses
are the LLM attention prep's (step 3), so this step builds the general part:
- **An int8 tensor's Transpose is the byte TRANSPOSE** (A = C = `K_I8`):
  - the transpose of the last axis, in tiles of 8 rows, its row strides 16-byte
    aligned (the K image's shape);
  - any other int8 transpose is refused: the unit's COPY reads no int8, and the host op
    knows no int8 storage.  So is a change of exponent.
- **`host_emu`'s row-ops model has the int8 kind:**
  - one-byte elements and rows;
  - `sat8` on the stream ops and ROPE;
  - TRANSPOSE in bytes, its destination at any byte.
- **Tests:** `test_rowops8.py`: three byte transposes (granules apart or contiguous; 3-D
  and 2-D) on `host_emu`, and the refusals.
- **Step 3 brings the rest:** the attention prep's ROPE / COPY into int8 caches.

**Step 3, SmolLM2-135M: the study (2026-11-25).**  The attention as the 8-bit kernels
compute it.

**The operands' roles are the int16 design's** (`llm_nodes.LlmAttnConvNode`).
§10.9 had q·Kᵀ's and P·V's conv weights the wrong way round.
- **q·Kᵀ on ConvKernel8:**
  - the weights are the K cache rows: int8 at ±127, the row-ops unit's `K_I8`, rows of
    HD = the layout of a 1 × 1 weight;
  - the image is q: int8 static from ROPE's `K_I8`, transposed by the byte TRANSPOSE;
  - one record per key, shift `f_q8 + 7 + f_k8 − f_s`.
  This is what the study computed already.
- **P·V on MatmulKernel8 (W8A16):** in the int16 design P is the conv weight, which
  ConvKernel8 would take only as int8 with one exponent per query row.  Instead:
  - A is the softmax's int16 P (query-major, at 2^-14), B the int8 V cache rows, k the
    runtime key count;
  - one call per head writes its rows into the merged `[T][H·HD]` at row stride `H·HD`;
  - no VectorOPKernel8 block writer is needed.

**The study's new policies:** `i8r1` (q / k rounded once by ROPE at the int8 exponents,
`sat8`) and `i8p16` (P·V as `matmul_w8a16` of the int16 P).  12 windows, the fine-tuned
models, Δ against the original float:

| | ppl | Δ | top-1 held-out | KL held-out | identical answers |
|---|---:|---:|---:|---:|---:|
| 135M `…+i8a16` | 18.267 | +0.61 % | 0.945 | 0.010 | 4/12 |
| **135M `…+i8a16+i8r1+i8p16`** | **18.256** | **+0.58 %** | **0.941** | **0.010** | **4/12** |
| **360M `…+i8a16+i8r1+i8p16`** | **13.859** | **+0.44 %** | **0.940** | **0.014** | **4/12** |

The attention as the kernels compute it costs nothing (360M `…+i8a16`: 13.856, +0.42 %).  `…+i8a16+i8r1+i8p16` is the
8-bit LLM's policy.

**Step 3, the plan: the decode entry first** (the maintainer's choice), then the prefill.
The decode step on the 8-bit platform, node by node:
- **RMSNorm, the residual adds, SiLU · up:** the row-ops unit's int16 ops (renamed).
  The norm and SiLU · up outputs are at `I8Cal`'s one int16 exponent (`x`, `x2`, `a`).
- **q / k / v, gate / up / down and the LM head:** W8A16 GEMVs on MatmulKernel8 (step
  2.1).
- **The attention prep on the unit (`drope`):**
  - ROPE of q into the q image and of k into the K cache row, as `K_I8` at `q8` / `k8`;
  - a COPY of v into the V cache as `K_I8` at `vc8`;
  - the caches are int8 states (`dma: "i8"`, group-major).
- **q·Kᵀ on ConvKernel8:**
  - weights: the K cache rows, int8, a runtime operand;
  - image: q, int8;
  - one record per key; the key count is a runtime value.
- **The softmax:** the host op (as in the int16 design's decode), P at 2^-14.
- **P·V on MatmulKernel8:**
  - A is P, int16; B is the group's V cache rows, int8 at a runtime k;
  - C is o_proj's input, int8 at `pv8`.
- **o_proj:** int8 A at `pv8` (as the study: P·V writes `pv8`, o_proj reads it exactly).

**The scores' per-head shift.**
- **The constraint:** ConvKernel8's output shift is per output channel (here: per key),
  but the study's scores need `sh_h = f_q8[h] + 7 + f_k8[g] − f_s[h]`, which varies with
  the head (a pixel of the call: q8 and s are per head).
- **The q image is a blocked x instead of a static one:**
  - its block shift δ is per (32 channels, pixel), i.e. per head: `δ_h = sh_h − S`
    with `S = min_h sh_h`;
  - the records' shift is S;
  - the kernel's `rne(Σ q·k·2^(7−δ_h) / 2^S)` is the study's `rne(Σ q·k·2^7 / 2^sh_h)`,
    exactly.
- **The δ plane is a constant** (the exponents are static): `[ceil(HD/32)][G·T]` bytes per
  group.  It needs `sh_h − S ≤ 7` within a group.

**Sub-steps:**
1. the frontend's 8-bit formats and int8 caches;
2. the attention prep's int8 jobs;
3. q·Kᵀ on ConvKernel8 with a runtime weight count;
4. P·V on MatmulKernel8 with a runtime k;
5. the gates: `llm_sched_check` (study == simulation) and `llm_host_emu` on a tiny Llama,
   then SmolLM2-135M.

**Step 3, the decode entry: sub-steps 1–4 and the tiny gates (2026-11-25).**
- **The frontend** (`LlamaFrontend(i8=True)`, `src/llama.py`; it needs `drope` and the
  FPGA decode attention, and refuses the prefill entries for now):
  - the caches are int8 DMA states at `k8` / `vc8`; their sink rows are the int16 ones
    rounded once to the int8 exponents, as the study's attention reads them;
  - the staging rows, the q image, the P·V outputs and o_proj's input are int8; P is at
    2^-14.
- **The prep** (`AttnPrepRoNode.i8`):
  - ROPE of q / k and the COPY of v as `K_I8`;
  - the q image is one byte TRANSPOSE (R = G);
  - the staging rows go into the caches as byte TRANSPOSEs of one-row tiles (the unit's
    COPY reads no int8).
- **`src/attn8.py`:**
  - q·Kᵀ on ConvKernel8 (`LlmAttnScores8Node`, `run_conv8_at`): the blocked x with its
    δ plane, as planned above;
  - P·V on MatmulKernel8 (`LlmAttnPV8Node`, `run_matmul8_off`): one W8A16 call per KV
    group of G rows (the GEMV path for G ≤ 4), writing its rows of the merged tensor in
    place (the int8 views in Data_t words).
- **The V cache rounds once.**  The study rounded v twice: first to the int16 V cache
  exponent `vc`, which only the int16 P·V needs (p12), then to `vc8`.  With `i8r1` it now
  rounds v once, as the unit's COPY does.  The 135M row above is re-measured so (with v
  rounded twice: ppl 18.264, +0.59 %, 2/12 identical answers).
- **Found on the way:** the DMA states' initial values were written as int16 (the
  encoding and the group-major scatter).  An int8 state now gets an int8 image and a byte
  scatter (`_state_scatter8`).
- **Gates on the tiny Llama** (`test/test_attn8.py`):
  - the simulation equals the study bit for bit over six decode steps whose caches the
    study's prefill filled; the policy without `i8r1` differs by 0.3 to 0.85 in the logits;
  - the generated C on the software kernels equals the simulation.
- **Gates on SmolLM2-135M** (the fine-tuned checkpoint, `llm_study.py formats` of the
  policy; the decode entry: 695 nodes):
  - the simulation equals the study bit for bit over 8 greedy decode steps after the
    study's prefill of the `factual` prompt (37 tokens);
  - the generated C on the software kernels equals the simulation.

**Step 3, the prefill entries (2026-11-25).**
- **The prep with T rows:**
  - at the first layer the q staging rows are zeroed (a COPY of their int8 rows as
    int16 pairs);
  - the q image is one byte TRANSPOSE of 8-row tiles per group;
  - the cache rows go in at the runtime pos, as in decode.
- **q·Kᵀ** is unchanged: a pixel's δ is its head's.
- **The softmax** runs on VectorOPKernel8's unit (column mode), P at 2^-14 (`smx_cfg`'s
  f_p field).
- **P·V** is one W8A16 GEMM per group: B row-major, G·T rows, into `o_g [G][T][HD]`.
- **The merge is a row-ops node** (`AttnMerge8RoNode`).  For T > 1 a group's rows are
  not contiguous in `pv`; the int16 design writes them through ConvKernel's y channel
  pattern, which MatmulKernel8 does not have.  So per group one byte TRANSPOSE of one-row
  tiles moves them.
- **Gates:**
  - **tiny** (`test/test_attn8.py`): a session of the entries (prefills of one and two
    chunks, the head, six decode steps) equals the study bit for bit; the prefill entry's
    C equals the simulation;
  - **SmolLM2-135M:** sessions of the `factual` and `code` prompts (37 / 42 tokens: three
    chunks over buckets 16 / 64, then 8 greedy decode steps) equal the study bit for bit;
    the 64-row prefill entry's C equals the simulation.

**Step 3, the library (2026-11-25).**
- **One copy of every weight.**  On the 8-bit platform `llm_entries.entry_graphs` has the
  prefill GEMMs read every weight in the decode GEMVs' row-major image (kw = 1).
  MatmulKernel8 streams B once per 4-row panel whatever its layout.
- **The chat scripts follow the platform** (`AXI_PLATFORM=kv260_i8`):
  - `llm_project.policy()` adds `+i8a16+i8r1+i8p16`;
  - `frontend()` passes `i8`;
  - the default formats are the whole policy's (I8Cal calibrates under it);
  - `llm_host_emu.py` compiles against the 8-bit kernels' models
    (`host_emu.emu_files`).
- **SmolLM2-135M's library** (the fine-tuned checkpoint, buckets 16 / 64 / 256):

  | | 8-bit | int16 (`chat.pool_mib`) |
  |---|---:|---:|
  | DMA pool | 168.7 MiB | 299 MiB |
  | of which weights | 147.4 MiB | |
  | of which KV caches | 11.6 MiB | |

  - no weight in a second layout;
  - `llm_host_emu.py`: the generated library on the software kernels equals the
    simulation for every logits vector of the gate prompts (`factual` with its second
    turn, `summarise`, `multi-turn`; 16 decode steps each), and a re-open reproduces them.

**Step 3, on the board (2026-11-25).**  The 8-bit block design's bitstream (§10.11, id
`a342f1f47f5a`, archived in `/mnt/data/bitstreams/kv260_250_i8_a342f1f47f5a` with the
kernels-only overlay) on the KV260:
- the PS ports read 128 bits; the 8-bit kernels' new registers (`fmt`, `shift`) write
  and read back;
- the 8-bit drivers come from the `driver_<k>_i8_rtl` targets
  (`generate_llm_project.py --driver-dirs`);
- **SmolLM2-135M's library: the logits bit-exact with the simulation** (`llm_board.py`:
  `factual` with its second turn, `summarise`, `multi-turn`, 32 decode steps each, 33/33
  every one; a re-open reproduces them).

| SmolLM2-135M | 8-bit (`a342f1f47f5a`) | int16 (production, RPU_PLAN §13.12) |
|---|---:|---:|
| decode | **28.3 ms/token** (35 tokens/s) | ≤ 48.5 ms/token |
| prefill 16 / 64 / 256 tokens | 77 / 288 / 1185 ms | ≈ 83 / 100 / 400 ms |
| CMA used | 167.9 MB | ≈ 300 MB |

- **Decode is 1.7× faster:** the GEMVs read half the bytes.
- **The prefill is 3× slower from 64 tokens on:** the W8A16 GEMMs on MatmulKernel8 (P1,
  §10.9) against the int16 design's ConvKernel.  P4 (§10.9: ConvKernel8 with int16 conv
  weights) is the lever.
- **Next:** the 360M library (its board run needs disk on the board: 686 MB free of 29 GB),
  the prefill lever, the other models (§11).

**The prefill lever, priced (2026-11-25).**  The 135M linears at 256 rows in Verilator
with ideal memory (`--timing fast`; the default `rand` timing gives about 2/3 of these
rates):

| engine | 576 → 576 | MAC/cycle |
|---|---:|---:|
| **P1:** MatmulKernel8, W8A16 (today) | 701 558 cycles | 121 (all seven linears: 120 – 125) |
| **P3:** ConvKernel8 unswapped, W8A16 (x = the activation, 256 pixels) | 724 522 | 117 |
| ConvKernel8 swapped, int8 conv weights, 1 × 1 over 576 pixels | 334 984 | 253 |
| ConvKernel8 swapped, int8 conv weights, 1 × 4 image (the int16 design's geometry) | 169 553 | 501 |

- **P3 is no faster than P1:** a 1 × 1 conv over 256 pixels is bound by its weight
  loads.  That is why the int16 design swaps the roles.
- **P4's ceiling** is the swapped image geometry with two weight planes: about 250
  MAC/cycle, 2× P1, as estimated above.
- **For 135M's 256-token prefill:**
  - P1's linears are 223 M cycles (0.89 s of the 1.185 s measured on the board);
  - P4 would take them to about 0.43 s and the prefill to about 0.72 s (−39 %);
  - that is still about 1.8× the int16 design's 0.40 s, whose ConvKernel runs the
    linears at 512.
- **P4's cost:**
  - ConvKernel8 RTL: the int16-weight mode (the two planes in the weight cache, codes 7 − δ
    and 15 − δ, the one-hot grown to 16 bits), its oracle and fixtures, timing, and the
    block design rebuilt;
  - the scheduler's swapped-roles lowering on the 8-bit platform, with each linear's
    spread of fw − f_out within δ (≤ 7: SmolLM2-135M / 360M and SmolVLM's vision fit with
    no margin).

### 11.5 P4: the prefill linears on ConvKernel8 (2026-11-25)

The maintainer's choice after §11.4's pricing: implement P4 (§10.9).

**The W8A16 operand's rule** (the maintainer's choices: in the kernels; then the low byte).
- **Why:** P4's int16 conv weights are split into two int8 planes, `w = hi · 2^8 + lo`, that
  ride the packed DSP pair.  §10.9 checked the field sums but not the pre-adder: the pair's
  word `w1 · 2^19 + w0` must fit 27 bits, so the upper slot `w1` takes [−127, 127] only
  (−128 beside a negative `w0` overflows).  That is why every ConvKernel8 conv weight is
  [−127, 127].  The lo plane would need all 256 residues of `w mod 256`.
- **The rule** (`int8_spec.w16_operand`): the int16 operand is saturated to [−32 639,
  32 639] and a low byte 0x80 is read one higher; then both planes
  (`int8_spec.w16_planes`) lie in [−127, 127].
  - It applies to MatmulKernel8's int16 A and ConvKernel8's int16 conv weights, whatever
    wrote them; ConvKernel8's int16 x keeps the full range (its 9-bit patch lanes).
  - It moves values within 0.4 % of int16 saturation, and 1 LSB on 1/256 of the others.
  - In the kernels, so the producers (the row-ops unit, the host ops, VectorOP) stay as
    they are for every model, and a token's linears compute the same in decode (GEMV) and
    prefill (P4).
- **The alternative measured: P3 with an image geometry.**  ConvKernel8's int16-x mode
  unswapped, in Verilator with ideal memory: 1 × 2 / 1 × 4 images 232 / 252 MAC/cycle,
  K = 1536 254, a 4 × 1 image over 64-token rows 238.
  - It is as fast as P4, exact, with no RTL change.
  - But its LLM weight becomes ConvKernel8's output-channel-major conv weight, which the
    decode GEMV cannot read: a second copy of every linear weight (135M's pool 169 →
    about 316 MiB), plus row-ops transposes around every linear.
  - Not taken: P4 keeps one copy (the decode GEMV's image is P4's x).
- **The study** (`llm_study.py` `i8a16`): the linears' int16 inputs go through
  `w16_operand`.  An o projection whose input P·V wrote as int8 now takes the int8 path,
  as MatmulKernel8 reads it: as a W8A16 operand that int8 times 2^7 has a low byte 0x80
  whenever it is odd.

**Sub-steps:**
1. the rule: `int8_spec`, MatmulKernel8's A writer, its oracle and fixtures, the
   scheduler's and the study's W8A16 (done 2026-11-25);
2. ConvKernel8's int16-weight mode: the weight loader's planes and clamp, two sweeps
   per channel tile with codes `7 − δ` and `15 − δ`, the one-hot grown to 16 bits; the
   oracle, fixtures, random jobs, timing (done 2026-11-25, below: the planes interleaved
   in one window instead of two sweeps);
3. the scheduler: the prefill linears in swapped roles on ConvKernel8 (the activation the
   int16 conv weight, the LLM weight the blocked int8 x with its δ per feature, one
   record shift), sharing the decode GEMV's weight bytes where the image allows (done);
4. the block design, then the board (`llm_board.py`).

**Sub-step 2: ConvKernel8's int16 conv weights (2026-11-25).**
[CONV_I8_RTL_KERNEL](../kernels/CONV_I8_RTL_KERNEL.md):
- **The contract:** fmt b5 = conv weights int16, in the standard layout at 2 bytes an
  element (two 16-byte words a position).  Only with an int8 x (static or blocked), a
  standard conv and kh · kw ≤ 32; a job outside that writes nothing.  The y modes, the
  records and the padding are unchanged; the register map too (the driver is unchanged).
- **The arithmetic** is `w16_operand`'s: acc = bias + Σ w16_operand(w) · x' (40 bits,
  wrapping), then the usual requantization.  The weight loader applies the rule per lane
  on the bytes and writes a position's two planes as two cache positions.
- **One window, not two sweeps.**  Each tap is two instants of the window: its high
  plane at code 15 − δ, then its low plane at 7 − δ (the high instant ORs 8 into the
  code; the one-hot grew to 16 bits).  One patch beat serves both instants.
  - Two sweeps would have needed the low sweep next to its high one for the weight slab
    they share (the int16 x's order runs all of a tile's high sweeps first), a line-buffer
    replay with the chunk height capped for it, and the slab protocol changed.
  - One window stores each window's sums once and has no accumulator round trip.
  - Its sums are the same sums in another order, of a 40-bit accumulator that wraps: the
    same arithmetic, bit for bit.
- **Speed** (Verilator, ideal memory, blocked x, int16 y):
  - the 576 → 576 linear over 256 tokens (1 × 4 kernel): 169 553 → 335 694 cycles (1.98×,
    253 MAC/cycle);
  - with kw = 1: 334 984 → 335 002, as int8 weights (that window was half idle before);
  - 576 → 1536 and 1536 → 576: 1.98× and 1.99×.
- **Area and timing:** 300 MHz out of context on the first run (WNS +0.015 ns), 18.6 k
  LUT (+0.4 k), 30.7 k FF (+0.3 k); BRAM, URAM and DSPs unchanged.
- **Verified:**
  - 10 new fixtures from `int8_spec`, with the operand rule's corners planted: P4's
    linears (kw 1 / 2 / 4, blocked and static x, int8 / int16 / blocked y), a 3 × 3 conv
    with padding, a 5 × 6 window, three raw ones;
  - 5 400 random jobs, about 12 % with int16 weights;
  - the DSP48E2 check with codes 0–15;
  - the 28 earlier fixtures unchanged, and every existing mode at its earlier cycles.
- **xsim:** `cv8_xload` / `cv8_drain` used four signals before their declarations (Vivado
  synthesis and Verilator accept that, xvlog does not); they are declared first now, and
  `xsim_conv_i8_rtl` elaborates against `unisims_ver` (the DSP48E2 primitives).  The int16
  kernel's `xsim_conv_rtl` lacks the same library (left as it is).

**Sub-step 3: the scheduler (2026-11-25).**  `src/matmul_conv8.py`:
- **Which MatMuls:** on the 8-bit platform, a MatMul with an int16 A at one exponent, a
  constant [K][M] B, an int16 C, at least 16 rows, no batch, and its features' shifts
  `sh_j = e + f_w[j] − f_out[j]` within 7 of each other becomes a `MatmulConvNode` with
  `k8`.  Decode's GEMVs and o_proj (its input is P·V's int8, which may hold −128) stay
  on MatmulKernel8.
- **The call** (`run_conv8_at`): the conv weights are A, x is B's int8 image (the decode
  GEMV's, `matmul8.encode_b`), the δ plane gives feature j `δ_j = 7 − (S − sh_j)`, the
  records shift S = max sh_j, and fmt is x blocked | y int16 | conv weights int16.  It
  simulates as MatmulKernel8 does (`matmul8.simulate`): the same arithmetic, so the study
  is unchanged.
- **One copy of every weight:** `llm_entries.entry_graphs` reads every weight a prefill
  reads in the image of kernel width `kw_for(K)` (4, 2 or 1), in prefill (P4, and o_proj
  on MatmulKernel8) and decode.
- **Enabled by** `kernels.conv.w16` (false until a bitstream carries the mode;
  `AXI_CONV_W16=1` for the tests); `host_emu`'s ConvKernel8 models the mode.
- **Gates** (`test/test_matmul_conv8.py`):
  - a lowered MatMul's simulation equals `int8_spec`'s W8A16 with the rule's corners;
  - a spread of 8 keeps the MatMul on MatmulKernel8;
  - the generated C on the software kernels equals the simulation;
  - the tiny Llama's session with P4 equals the study, its library keeps one copy.
  - SmolLM2-135M with P4: 180 of the prefill's 210 linears on ConvKernel8 (every q / k
    / v / gate / up / down; their δ leave 0–4 bits to spare); the sessions of `factual` and
    `code` (three chunks, then 8 decode steps) equal the study bit for bit.

**Sub-step 4: on the board (2026-11-25).**
- **The bitstream:** the 8-bit block design rebuilt with P4's ConvKernel8 and the
  operand rule's MatmulKernel8 (the scratch build of §10.11, its IPs at core revision
  100 so the block design's upgrade swaps them).
  - id `9bba6431cc33`, archived in `/mnt/data/bitstreams/kv260_250_i8_9bba6431cc33`;
  - 250 MHz, WNS +0.093 ns (the worst path PoolingKernel8's, as before), 92.6 k LUT
    (+0.6 k), 118.5 BRAM tiles, 59 URAM, 619 DSP;
  - `kernels.conv.w16` is true on the 8-bit platform since this bitstream.
- **SmolLM2-135M's library with P4** (180 prefill linears on ConvKernel8, one copy of
  every weight): **the logits bit-exact with the simulation** (`llm_board.py`: every gate
  prompt 33/33, a re-open identical).

| SmolLM2-135M | P1 (`a342f1f47f5a`) | **P4 (`9bba6431cc33`)** | int16 (production) |
|---|---:|---:|---:|
| prefill 16 tokens | 77 ms | **61 ms** (−21 %) | ≈ 83 ms |
| prefill 64 tokens | 288 ms | **167 ms** (−42 %) | ≈ 100 ms |
| prefill 256 tokens | 1185 ms | **725 ms** (−39 %) | ≈ 400 ms |
| decode | 28.3 ms/token | 29.1 ms/token | ≤ 48.5 ms/token |
| CMA used | 167.9 MB | 169.5 MB | ≈ 300 MB |

- The 256-token prefill is where §11.4's pricing put it (about 0.72 s).
- The prefill is still 1.6–1.8× the int16 design's from 64 tokens on: its ConvKernel
  multiplies the linears at 512 MAC/cycle, P4 at 256.
- Decode is 1.7× faster than int16's; its 0.8 ms over P1's is the GEMVs' kw = 4 image.

### 11.6 SmolLM2-360M, and the 8-bit kernels on the board (2026-11-25)

**SmolLM2-360M** (the fine-tuned checkpoint of §9.9, `llm_study.py formats` of the 8-bit
policy), on the bitstream `9bba6431cc33` with P4:
- **the gates:** the scheduler's sessions (`factual` / `code`, three chunks, then 8 decode
  steps) equal the study bit for bit; the library on the software kernels
  (`llm_host_emu.py`) equals the simulation; **on the board the logits equal the
  simulation** (`llm_board.py`, every gate prompt 33/33, a re-open identical);
- **the library:** DMA pool 433.1 MiB (int16: 758), of which weights 399.3 MiB, no weight
  in a second layout; its 503 MB of weight files went into the board's `/dev/shm` (the
  root file system has 670 MB free).

| SmolLM2-360M | 8-bit (`9bba6431cc33`) | int16 (production) |
|---|---:|---:|
| decode | **70.8 ms/token** | ≤ 129 ms/token |
| prefill 16 / 64 / 256 tokens | 160 / 443 / 1855 ms | ≈ 1040 ms at 256 |
| CMA used | 426 MB | ≈ 758 MB |

**The 8-bit kernels' benchmarks** (`run_remote_perf.py --config perf_config_i8.json`: 45
cases over the 8-bit drivers, `bench_src/bench_<k>8.c`; baseline
`.claude/skills/perf-regression/baselines/kv260_i8-9bba6431cc33.json`), against the
production run of the int16 kernels the same day (× = int16 latency / 8-bit latency):

| kernel | case | 8-bit | int16 | × |
|---|---|---:|---:|---:|
| MatmulKernel8 | GEMV 1 × 576 × 1536, W8A16, kw 4 | 0.145 ms (24 MAC/cycle) | 0.330 ms | **2.28** |
| | GEMV 1 × 1536 × 576, W8A16, kw 4 | 0.147 ms | 0.303 ms | **2.06** |
| | FC 1 × 512 × 1000, int8 A | 0.076 ms | 0.154 ms | **2.03** |
| | GEMV 4 × 576 × 1536, W8A16 | 0.141 ms (101 MAC/cycle) | | |
| | GEMM 256 × 256 × 256 packed, W8A16 / int8 A | 0.628 / 0.614 ms (107 / 109) | 0.592 ms | 0.94 / 0.96 |
| | GEMM 256 × 576 × 576, W8A16, kw 4 (P1) | 3.50 ms (97) | | |
| ConvKernel8 | 3 × 3, 64 ch, 56² (int8 blocked x) | 0.916 ms (505 MAC/cycle) | 0.921 ms | 1.01 |
| | 1 × 1, 64 → 128, 56² | 0.435 ms (236) | 0.437 ms | 1.01 |
| | dw 3 × 3, 64 ch, 56² | 0.268 ms | 0.271 ms | 1.01 |
| | 3 × 3, 64 ch, 28², int16 x (W8A16) | 0.493 ms (234) | 0.269 ms | 0.55 |
| | P4: 576 → 576 / 576 → 1536 / 1536 → 576, 256 tokens | 1.40 / 3.59 / 4.23 ms (243 / 253 / 214) | | |
| VectorOPKernel8 | ADD 64K / 256K, int8 | 0.038 / 0.136 ms | 0.051 / 0.185 ms | 1.36 / 1.36 |
| | RELU 64K, int8 | 0.038 ms | 0.039 ms | 1.02 |
| PoolingKernel8 | MaxPool 2 × 2 / AvgPool 3 × 3, 28², int8 | 0.061 / 0.061 ms | 0.093 / 0.093 ms | 1.52 / 1.54 |
| | MaxPool / AvgPool 2 × 2, 56², int8 | 0.298 / 0.291 ms | 0.248 / 0.248 ms | **0.83 / 0.85** |
| RowOpsKernel8 | ROPE → int8, 576 × 256 | 0.196 ms | 0.196 ms | 1.00 |
| | TRANSPOSE: the int8 q image (G = 3, T = 256) | 0.066 ms | 0.078 ms | 1.19 |
| | TRANSPOSE: one-row byte tiles (256 rows × 3 groups) | 0.216 ms (0.91 GB/s) | | |

- **The weight-bound GEMVs are 2.0–2.3× faster** (half the bytes): the LLMs' decode.
- **The compute-bound GEMMs and int8 convs are as fast as int16's**, with fewer DSPs
  (ConvKernel8's grid packs two MACs a DSP: 294 DSPs for the int16 grid's 512 MACs a
  cycle).  The 8-bit design wins memory, decode bandwidth and area there, not speed.
- **The int16 operands' modes are slower by design:** two passes (W8A16 x 0.55×; P4 about
  half of the grid's 512, still 2.5× MatmulKernel8's GEMM on the same linear).
- **Open:**
  - PoolingKernel8's int8 mode is 14–17 % slower than int16 on 56 × 56 planes (and 1.5×
    faster on 28 × 28 ones): the loader's byte expansion, or the writer, on long rows;
  - VectorOPKernel8's int8 mode gains 1.3× from half the bytes, not 2×;
  - the one-row byte TRANSPOSEs (the int8 cache writes and the prefill merge) run at
    0.91 GB/s.
- The int16 modes of VectorOPKernel8, PoolingKernel8 and RowOpsKernel8 time as the int16
  kernels do.

### 11.7 Step 4: the CNNs at `i8` (2026-11-25)

**The policy is `i8`:** every tensor static int8 per tensor (unsigned after a ReLU), the
graph outputs int16.  It needs no kernel change, and it is as good as `i8b` where §9.7
measured both: LeNet 97.33 % either way, mnist-8 98.91 %, ResNet-18 73.20 % (agreement
96.6 %, better than `i8b`'s 95.6 %).

**The bridge:**
- `onnx_i8.annotate` writes the study's formats into the model's `axi.numeric`:
  - a static int8 tensor is `dma: "i8"` at its exponent;
  - an unsigned one is also listed under the new key `u8` (u stored as u − 128,
    `TensorInfo.u8`);
  - a graph output is int16 at its exponent.
- `cnn_i8_study.py sched` calibrates as the study does, writes `<model>_i8.onnx`, and checks
  the scheduler's simulation (the CLI's graph options) against `onnx_i8.run_i8`, bit for
  bit, on evaluation images.

**The scheduler** (`src/fuse8.py`, `src/conv8.py`, `src/matmul8.py`, `src/vectorop8.py`,
`src/pool8.py`):
- **A Conv's ReLU folds into ConvKernel8**, which has no activation.  An unsigned output's
  record bias subtracts 128 · 2^s, so the int8 saturation is the unsigned range [0, 255]:
  its lower end is the ReLU, exactly the study's clamp of the accumulator.
- **A ReLU6 folds the same way where 6 · 2^f ≥ 255** (the saturation reaches 6 first).  At a
  finer exponent the conv writes its unsigned input, and VectorOPKernel8's int8 mode clamps
  at 6 · 2^f.  The clamp of the rounded value equals the study's rounding of the clamped
  accumulator, so this too is exact.  It costs an element-wise pass, as at int16.
- **A Gemm's bias** (the scheduler's MatMul + Add) folds into MatmulKernel8's column records.
- **The unsigned operands:**
  - ConvKernel8: the record bias adds 128 · Σw · 2^7, and xpad is −128 · 2^7 (u = 0 in the
    padding);
  - MatmulKernel8: the same bias term;
  - VectorOPKernel8 and PoolingKernel8: their fmt offset bits;
  - `check_u8` refuses any other node that touches an unsigned tensor.
- **The weight-exponent cap** (`int8_spec.u8_weight_cap`, also in the study's encoder):
  - An unsigned output needs −128 · 2^s in the int32 record bias, so s ≤ 23.
  - ResNet-18's first conv has a near-dead channel (weights ≈ 1.5e-5, f_w = 23, s up to
    34), so its exponent is capped.
  - Re-measured with the cap (500 images): ResNet-18 and MobileNet v2 unchanged,
    MobileNet v1 80.20 → 79.20 %.
- **The stem rewrite** (`s2d_stem`, the CLI's default) is exact on int8 as well:
  - SpaceToDepth reorders bytes, its output in its input's format;
  - the 7 × 7 stem otherwise uses 3 of ConvKernel8's 16 input lanes (4.95 against 1.63 ms
    by the cost model);
  - the byte loop picks the even bytes of 64-bit loads, because the board's gcc 11 at -O2
    keeps a byte loop scalar: 0.37 ms against int16's 0.51 ms.
- `fc_conv` is off on the 8-bit platform.

**The gates.**  For each model:
- the simulation equals the study (images);
- the generated C on `host_emu`'s 8-bit kernels equals the simulation;
- on the board (bitstream `9bba6431cc33`), `test_inference` passes bit for bit;
- the latency is `inference_run`'s mean of 50 runs, against the int16 build of the same
  ONNX on production `b4e63457057a`.

| model | top-1 at `i8` (float) | sim == study | host_emu | board | 8-bit | int16 |
|---|---|---:|---|---|---:|---:|
| mnist-8 | 98.91 % (98.89), 9 800 images | 200 / 200 | ✓ | ✓ | **0.096 ms** | 0.116 ms |
| LeNet | 97.33 % (97.38) | 200 / 200 | ✓ | ✓ | **1.149 ms** | 1.238 ms |
| ResNet-18 | 73.20 % (73.40), agreement 96.6 %, 500 images | 20 / 20 | ✓ | ✓ | 20.97 ms | **19.97 ms** |
| MobileNet v2 | 78.40 % (77.40), agreement 91.4 % | 20 / 20 | ✓ | ✓ | **12.8 ms** | 17.6 ms |
| MobileNet v1 | 79.20 % (81.00), agreement 89.8 % | 20 / 20 | ✓ | ✓ | **19.8 ms** | 20.5 ms |

**Where ResNet-18's time goes** (per-layer profiles, both bitstreams):

| layer | 8-bit | int16 |
|---|---:|---:|
| stem SpaceToDepth | 0.37 ms | 0.51 ms |
| MaxPool 3 × 3 s2, 112² × 64 | 1.61 ms | 0.71 + 0.41 (its ReLU) ms |
| stage 4: 3 × 3, 512 → 512, 7² (three convs) | 1.82 ms each | 1.23 ms each |
| stage 4: 3 × 3 s2, 256 → 512 | 0.61 ms | 1.11 ms |
| the 16 other ReLUs | folded | ≈ 0.9 ms |

- **PoolingKernel8's int8 mode** is 2.3× the int16 pool on ResNet-18's 112 × 112 planes
  (14–17 % slower on 56 × 56 in the kernel benchmark, §11.6).  It is not in the kernel's
  cycles: with ideal memory this pool takes 123 570 cycles (0.49 ms) in both modes
  (POOL_I8_RTL_KERNEL §Performance).  So it is on the memory side; one candidate, not yet
  checked, is the int8 writer's byte-strobed words (output rows of 56 bytes, not whole DDR
  words).
- **ConvKernel8 on a weight-bound conv with a small output** (stage 4) is 1.5× slower,
  where the int8 weights should halve the bytes.
- MobileNet v1's 27 ReLU6s on VectorOPKernel8 take 1.6 ms, as its int16 passes do.

**Open:**
1. MobileNet v1 is 1.8 points under float at `i8`, MobileNet v2 within the gate but
   fragile (agreement 91.4 %).  Fine-tuning for a policy the kernels run is the next
   step: §9.8's weights target `i8bv+dwc+in16`, whose VectorOP blocks no kernel has yet.
2. Kernel speed: PoolingKernel8's int8 mode on large planes; ConvKernel8 on weight-bound
   convs with a small output; a clamp in ConvKernel8's drain (the ReLU6 pass).
3. The blocked policies:
   - `i8b`'s blocked conv outputs carry a fused ReLU, which the block rule must see:
     ConvKernel8's drain has none;
   - `i8bv` / `i8ba` need VectorOPKernel8 reading and writing blocks;
   - YOLOv5n needs SiLU on int8 (§10.4).
4. The demos: the image-classification and MNIST apps quantise their inputs into the int8
   input.

### 11.8 YOLOv5n: the int16 -> int8 activation (2026-11-25)

**What YOLO needs.**  A census of the fine-tuned YOLOv5n's formats (`onnx_i8.calibrate`,
8 COCO128 images) under its two candidate policies:

| op | `i8ba+a16+in16` (§9.8's fine-tune) | `i8+a16+in16` |
|---|---|---|
| Conv | 26 static int8 x, 33 blocked x, 1 int16 x (the image); y int16 (a16) | 59 static int8 x, 1 int16 x; y int16 |
| SiLU | 30 int16 → static int8, 27 int16 → blocked int8 | 57 int16 → static int8 |
| Add, MaxPool, Concat, Resize | static int8 | static int8 |

Without blocks, YOLO needs exactly one feature the kernels lack: an activation from an
int16 tensor at any exponent into static int8.  With blocks (`i8ba`), VectorOPKernel8 would
also need a channel-block writer (two passes over 32-channel groups).  No CNN needs a
fused activation in ConvKernel8's drain: YOLO's SiLU runs on VectorOP (a16).

**The maintainer's choice:**
- the int8 SiLU now; the block writer only if YOLO fine-tuned for the block-free policy
  `i8+a16+in16` misses int16's mAP;
- the RTL by a background agent.

**The arithmetic** (`int8_spec.act8*`; tests `test_int8_spec.py::TestAct8`):
- The study's function of the exact operand rounded once, `sat(rne(fn(x 2^-fi) 2^fo))`, is
  over the int16 grid a step function: non-increasing below a split point and
  non-decreasing from it (SiLU, GELU; ReLU-like and sigmoid-like have split −32 768).
- Each branch is a sorted table of 255 thresholds and a pad.  The output's index (the code
  + 128, or the unsigned code) is the count of thresholds ≤ x', with x' = x on the upper
  branch and −x below the split.
- The kernel finds the count by an 8-step binary search.  The stored byte is the index −
  128, for signed and offset outputs alike.
- `act8_table` derives the tables from the function on all 65 536 inputs and checks them,
  so the mode is exact by construction.  It is generic: GELU, sigmoid, any activation with
  one extremum.
- The kernel reads the table per job: 2 KiB (512 int32), with the split in a register.

**The hardware** (VECTOROP_I8_RTL_KERNEL, `rtl/vo8_tab.sv`, by a background agent):
- **Registers:** fmt b0 + b4 (`0x11`) selects the mode, `tab` at 0xA4 / 0xA8 (the table's
  address, 16-byte aligned), `split` at 0xB0.
- **The table** is read at every job's start on b's port (128 words), while a's first
  reads queue.
- **The search:** steps 7–2 in small LUT RAMs shared by the 8 lanes, steps 1–0 in one
  RAMB18 per lane pair and step.  Entries are saturated to 17 bits as they load, which
  never changes a comparison.
- **The rate:** one int16 word (8 elements) a cycle with ideal memory.  65 536 elements
  take 8 648 cycles (the int8 ADD 8 388); an 80 × 80 × 16 YOLO SiLU takes 13 244.
- **Out of context:** +1 724 LUT (13.7 k), +4 BRAM tiles, WNS +0.116 ns at 300 MHz, no
  `Synth 8-4767`.
- **Tests:** 30 int8 fixtures (21 before, kept byte-identical; 9 for the table mode, one
  over all 65 536 inputs), random jobs with random tables and splits (300 in ctest, 15 000
  more by hand), lint, the driver (`XVectoropkernel8_Set_tab` / `_split`), xsim.
- **The block design** with it: about 94.3 k LUT, beyond the 92.6 k that routed.

**The scheduler:**
- `vectorop8`: a SiLU / GELU from an int16 tensor into an int8 one is the table mode
  (`run_act8`), its table a 2 KiB constant of the weight pool.  `vectorop_act` lets it
  through on the 8-bit platform.
- The int8 host copies: Concat, Resize and the strided copies in bytes (`copy_nd8`,
  `concat8`).  An in-place Concat's views use byte offsets; int8 Slice pieces stay copies.
- The int16 image's stem rewrite: SpaceToDepth carries its input's exponent.
- `host_emu`'s VectorOPKernel8 model has the table mode.
- `yolo_study.py sched`: the gate.

**Gates so far:**
- `test_cnn8.py::test_tiny_yolo`: a YOLO-shaped graph, with both stems, equals the study and
  `host_emu`.
- **YOLOv5n** (original weights, `i8+a16+in16`): 8 / 8 COCO128 images bit-exact with the
  study on every head:
  - nodes: 60 ConvKernel8 convs, 64 VectorOPKernel8 calls (57 table SiLUs, 7 int8 Adds),
    3 int8 MaxPools, 13 Concats, 2 Resizes, the stem's SpaceToDepth;
  - `host_emu` equals the simulation.

### 11.9 Without MatmulKernel8: every MatMul on ConvKernel8 (2026-11-26)

**The maintainer's decision:**
- MatmulKernel8 leaves the 8-bit configuration (its block design, platform and scheduler);
  every GEMM and GEMV runs on ConvKernel8.
- Production int16 keeps its MatmulKernel.
- ConvKernel8 stays as it is, and the slower GEMVs are accepted.

**What it costs and frees** (testbench cycles, ideal memory; the board's MatmulKernel8 for
comparison):

| GEMV 1 × 576 × 1536 | MAC/cycle |
|---|---:|
| MatmulKernel8: its weights through both read ports | 31 (board 24) |
| ConvKernel8, the weights as conv weights, an int8 row (kw 4) | 15: its one weight port |
| the same with an int16 row (W8A16) | 7.7: two sweeps |
| ConvKernel8, P4's roles, one row (the weight image as x) | 12.4: the x path |

- **The GEMMs gain:** P4 already runs the prefill linears at ~240 MAC/cycle, 2–4× MatmulKernel8.
- **The GEMVs lose:** the LLM decode linears and the LM head run at about half
  MatmulKernel8's rate.  SmolLM2-135M's decode is estimated at 29 → ~45–50 ms/token,
  int16's speed.
- **The area:** dropping MatmulKernel8 frees about 20.5 k LUT and 146 DSP in the 8-bit design.

**The dataflow:**
1. **Linears with constant weights** (decode, prefill, LM head): P4's swapped roles for any
   row count.  One weight copy, the kw image, which decode and prefill share as today.  A
   shift spread beyond 7 is split into column groups.
2. **o_proj:** P·V writes the o input as int16 at one exponent (the study's new modifier
   `i8o16`, replacing the int8 `pv8`), so o_proj is a W8A16 linear like the others.
3. **P·V:**
   - P (int16, 2^-14, the same operand rule as MatmulKernel8's A) is ConvKernel8's int16
     conv weights;
   - the V cache rows of the group are x (in_ch = the runtime key count ≤ 1 024, the
     library's context, so no interleaved cache);
   - the head outputs are merged through the y channel pattern, as in the int16 design.
4. **A CNN's Gemm** (int8 A, one row): a one-pixel 1 × kw conv.
5. **The platform:** `kv260_i8` without MatmulKernel8; a MatMul that cannot go to ConvKernel8
   is refused.

**The gates** are the usual ones (simulation == study, `host_emu`, the board), then a block
design without MatmulKernel8 and its bitstream.

**Progress (2026-11-26):**
- **The platform:**
  - `kv260_i8.json` `matmul.present: false`;
  - the 8-bit kernel registry has no MatmulKernel;
  - `synthesize_kv260_i8` packages four IPs;
  - VectorOPKernel8's control block is 41 argument words with the table activation's
    registers, which the R5 recorder copies.
- **The scheduler:**
  - P4 takes every row count (`MIN_ROWS` 1) and simulates itself
    (`matmul_conv8.simulate`, the W8A16 arithmetic MatmulKernel8 had);
  - `attn8.LlmAttnPV8Node` is a ConvKernel8 call (fmt `0x24`: int16 weights, int16 y),
    through the y channel pattern in prefill, so the merge is in place in decode and
    prefill alike;
  - `fuse8.gemm_convs` rewrites a one-row int8 Gemm as a 1 × kw Conv (kw 2 for K = 1 280);
  - `matmul8.refuse` names any MatMul left over;
  - MatmulKernel8's call path is gone: its helpers, `MatmulNode`'s 8-bit emission,
    `host_emu`'s model, `test_matmul8.py`, the int8 prefill merge `AttnMerge8RoNode`, and
    the MatmulKernel8 benchmarks (`perf_config_i8.json.example`: 32 cases).
- **The study:** `i8o16`, P·V into int16 at the `pv` class's coarsest exponent.
  `llm_project.I8_FLAGS` and the tiny Llama's policy carry it.  SmolLM2-135M on the 12
  windows of step 2's table (float 18.151): `…+i8a16+i8r1+i8p16+i8o16` ppl **18.252
  (+0.56 %)**, top-1 held-out 0.950, KL 0.0078, 3/12 identical answers — against 18.256
  (+0.58 %), 0.941, 0.010 with the int8 o input.
- **Gates:**
  - the tiny Llama's session equals the study and `host_emu` (decode and prefill);
  - the CNN and YOLO tests' classifiers are convs;
  - SmolLM2-135M: every MatMul lowers — 210 linears a prefill bucket, 211 in decode, the
    49 152-column LM head — none left over.
- **The overlay without MatmulKernel's node:** `cormorant.dts` minus `fabric_matmul`; the
  other kernels keep their interrupts (MatmulKernel's concat input tied to 0).
- **A study fix found on the way:** `onnx_i8` computed a conv with an int16 x (the image,
  `in16`) on the int8 grid f + 7 + f_w, rounding the bias 2^7 finer than ConvKernel8's
  int16-x mode can.  The study now does what the kernel does: the sums `matmul_w8a16` on
  f + f_w, the bias there.  The original YOLO's float16 biases had hidden it; the
  fine-tuned YOLO's first conv was off by 1 LSB.

**The bitstream `ee5114712427`** (2026-11-26; scratch hw8, archived in
`/mnt/data/bitstreams/kv260_250_i8_ee5114712427`):
- the block design without MatmulKernel8: its interconnect slots compacted, the
  SmartConnect at 4 outputs, its interrupt input tied to 0;
- the IPs at core revision 101, VectorOPKernel8 with the table activation (§11.8);
- the overlay without `fabric_matmul`.

| | `ee5114712427` | `9bba6431cc33` (with MatmulKernel8) |
|---|---:|---:|
| LUT | **72.4 k** (61.9 %) | 92.6 k |
| BRAM tiles | 100.5 | 118.5 |
| DSP | 473 | 619 |
| URAM | 59 | 59 |
| WNS / WHS at 4 ns | +0.073 / +0.010 ns | +0.093 / +0.010 ns |

No `Synth 8-4767`; the PS ports 128-bit; the board shows four kernel UIO devices.

**On the board:**
- **The CNNs** (`run_remote_tests.py`, `test_inference` bit for bit against the simulation): 6 / 6
  — mnist-8, LeNet, ResNet-18, MobileNet v1 / v2 fine-tuned for `i8`, YOLOv5n fine-tuned for
  `i8+a16+in16` (its 57 SiLUs in the table mode).
- **Their latency** (`inference_run`, mean of 50):

  | model | `ee5114712427` | with MatmulKernel8 | int16 production |
  |---|---:|---:|---:|
  | mnist-8 | 0.098 ms | 0.096 ms | 0.116 ms |
  | LeNet | 1.148 ms | 1.149 ms | 1.238 ms |
  | ResNet-18 | 21.76 ms | 20.97 ms | 19.97 ms |
  | MobileNet v1 | 19.76 ms | 19.76 ms | 20.52 ms |
  | MobileNet v2 | 14.03 ms | 12.8 ms | 17.58 ms |
  | YOLOv5n | 45.48 ms | – | 44.77 ms |

  ResNet-18 and MobileNet v2 pay for their classifier (a GEMV) on ConvKernel8: +0.8 and
  +1.2 ms.
- **SmolLM2-135M** (`llm_board.py`): the logits bit-exact with the simulation, every gate
  prompt 33 / 33, a re-open identical; the DMA pool 178.4 MiB.

  | SmolLM2-135M | `ee5114712427` | `9bba6431cc33` | int16 |
  |---|---:|---:|---:|
  | decode | **74.7 ms/token** | 29.1 ms/token | ≤ 48.5 ms/token |
  | prefill 16 / 64 / 256 | 77 / 164 / 639 ms | 61 / 167 / 725 ms | ~83 / 100 / 400 ms |

  Decode is 2.6× slower than with MatmulKernel8, past the estimate (45–50 ms):
  - the one-row GEMVs on ConvKernel8's x path run below the testbench's ideal-memory
    12.4 MAC/cycle on the board;
  - the 256-token prefill gains from o_proj on ConvKernel8.

**Accuracy of the fine-tunes for the policies the kernels run:**
- MobileNet v1 (`i8`, 500 images): 80.40 % (float 81.00 %), agreement 97.2 %;
- MobileNet v2: 78.60 % (77.40 %), 94.0 %;
- YOLOv5n (`i8+a16+in16`, COCO128): mAP@0.5:0.95 **0.3421** (int16 0.3429, float 0.349).
  No channel-block writer is needed.

### 11.10 ConvKernel8 faster (2026-11-26)

**The maintainer's decision:** both steps, the GEMV path first, the RTL by a background
agent:
1. **A few-row GEMV path.**  The decode linears and the LM head in P4's roles: out_ch =
   the A rows (1 in decode), the int16 A as conv weights (two instants a tap), the weight
   image as x.  They run at 12.4 MAC/cycle with ideal memory.  The issue, not the memory,
   caps them near 16: one of the 16 output columns works and each tap takes two instants.
   - The aim is ~32 MAC/cycle, one weight byte a cycle per pixel lane: the idle columns
     (for instance the hi and lo planes on two of them) and the weight image through two
     read ports (gmem1 idles in these jobs).
   - The target is SmolLM2-135M's decode back toward MatmulKernel8's 29 ms/token, from
     74.7.
2. **1024 MAC/cycle by 32 input lanes.**  More pixels or output channels would double
   the accumulators' UltraRAM, and 59 of the 64 are used.  The reduction dimension
   touches the accumulators once a window.
   - Two 16-DSP chains per pixel and channel pair, summed in the accumulating stage: the
     packed pair's 19-bit fields hold 16-term sums only.
   - A 32-lane weight cache and patch in block RAM, about +256 DSP (775 free).
   - For CNN 3 × 3 convs (~505 of 512 MAC/cycle today: about 13 of ResNet-18's 21.8 ms)
     and P4's prefill (~240), up to 2×.

**Step 1 done (2026-11-26, the RTL; `doc/kernels/CONV_I8_RTL_KERNEL.md` §The x stream
and the paired planes).**  Measured, the premise above was half right: the x path bound
the GEMVs, not the issue.
- **The bound:** int8 conv weights (one instant a tap) took the same 73 k cycles as int16
  ones for 576 → 1536.  The x loader kept one input row in flight against the read
  latency, about 12 bytes a cycle.
- **The x stream:** a 1 × kw GEMV-shaped job's x bypasses the line buffer, its channels
  split over gmem0 and gmem1 (32 bytes a cycle, 16/17 of it with a blocked x's δ words).
- **The paired planes:** int16 weights with ≤ 8 output channels take a tap's two planes in
  one instant, on a packed pair's two fields.
- **The interface:** chosen from the job's registers, so the register map, the layouts and
  the scheduler are unchanged.  gmem1's outstanding reads go 8 → 16.
- **Cycles,** testbench, ideal memory / the bench's random timing:

  | job (out_ch 1) | before | after | random timing |
  |---|---:|---:|---:|
  | 576 → 1536 | 73 111 | 31 232 (2.34×) | 2.10× |
  | 1536 → 576 | 72 123 | 30 365 (2.38×) | 2.11× |
  | LM head 576 → 49 152 | 2 285 353 | 945 237 (2.42×, 30 MAC/cycle) | 2.20× |
  | P4 prefill 256 tokens | 335 694 | 335 694 | unchanged |

- **Verification:** 53 fixtures (15 new), random jobs over 14 seeds, five mutations
  caught, and ConvI8RtlDsp.
- **Out of context at 300 MHz:** WNS +0.038 ns; 20.9 k LUT (+2.4 k), 32.9 k FF; BRAM, URAM
  and DSP unchanged.
- **For step 2:** the GEMVs are now bound by their weight bytes (two ports × 16 B), so 32
  input lanes will not speed them up; step 2 is for the MAC-bound jobs.

**On the board (2026-11-26).**
- **The first bitstream, `c032ed5fd4fa`** (gmem1 on HPC1 as before): bit-exact, the six
  CNNs and SmolLM2-135M 33 / 33, but decode only 74.7 → 66.8 ms/token.
- **The GEMVs depended on where the channel planes sit.**  One-row P4 GEMVs (`bench_conv8`,
  in_ch 144, kw 4) by plane stride S = in_h · in_w:
  - at 4–24 KB multiples of 4 KB: 6.6–7.3 GB/s, the testbench's ~28 MAC/cycle;
  - otherwise 1.9–3.6 GB/s, the further from a 4 KB multiple the slower (2 KB: 2.4,
    6 KB: 2.1).  SmolLM2's planes are 2 304 and 6 144 bytes, so its decode GEMVs ran at
    the old path's rate (576 → 1536: 0.348 → 0.445 ms).
  - The row count and width don't matter (16 × 256, 32 × 128 and 64 × 64 are identical),
    nor do the δ words, and the old loader is flat at 2.6–2.7 GB/s.
  - The DDR controller's map (ADDRMAP, read on the board) is plain: byte bit 6 the bank
    group, 3–5 and 7–13 the column, 14–15 the bank, 16+ the row.  It does not explain a
    2 KB stride being slow.
- **The cause was gmem1's path through the CCI (HPC1).**  The bitstream **`5fe32857de1e`**
  moves ConvKernel8's gmem1 (the weights, half of a GEMV's x) to its own interconnect on
  **S_AXI_HP3_FPD** (DDRC port 5; scratch `hw8/w_hp3.tcl`; WNS +0.067 ns):
  - every stride runs at 6.6–7.4 GB/s, except a multiple of 32 KB, where the 16 channels
    sit in one or two DRAM banks (32 KB 4.7, 64 KB 2.5);
  - the GEMVs: 576 → 576 0.130 → 0.053 ms, 576 → 1536 0.348 → 0.131 ms (MatmulKernel8 0.145),
    1536 → 576 0.335 → 0.127 ms; the LM head 25.0 → 12.2 ms (its planes are 6 × 32 KB);
  - the weight loader off the CCI speeds the rest up too: the 256-token 1536 → 576 linear
    4.23 → 3.58 ms, the decode q·Kᵀ 0.037 → 0.031 ms.

  | | `5fe32857de1e` | `ee5114712427` | int16 production |
  |---|---:|---:|---:|
  | SmolLM2-135M decode (ms/token) | **37.0** | 74.7 | ≤ 48.5 |
  | prefill 16 / 64 / 256 (ms) | **52.5 / 151.6 / 594.7** | 77 / 164 / 639 | ~83 / 100 / 400 |
  | ResNet-18 (ms) | **19.24** | 21.76 | 19.97 |
  | MobileNet v1 / v2 (ms) | **18.17 / 12.55** | 19.76 / 14.03 | 20.52 / 17.58 |
  | YOLOv5n (ms) | 45.10 | 45.48 | 44.77 |
  | mnist-8 / LeNet (ms) | 0.097 / 1.131 | 0.098 / 1.148 | 0.116 / 1.238 |

  Every gate bit-exact: the six CNNs (`run_remote_tests.py`), SmolLM2-135M 33 / 33.
- **The LM head's banks (the scheduler):** a one-row P4 MatMul whose planes are a multiple of
  32 KB runs as column chunks (`matmul_conv8.col_chunks`, the image chunk after chunk, a
  call and a δ plane per chunk).  SmolLM2's LM head is 4 chunks of 12 288 columns (planes of
  48 KB): 12.2 → 4.1 ms (6.9 GB/s).
- **SmolLM2-135M with the chunked LM head on `5fe32857de1e`:** logits bit-exact 33 / 33,
  decode **29.0 ms/token** (MatmulKernel8 29.1, int16 ≤ 48.5); prefill 16 / 64 / 256
  tokens 45 / 144 / 587 ms.
  - The decode profile: the linears 18.9 ms (5.6 GB/s), the LM head 4.1, attention 4.2
    (the host softmax 1.55), other 2.1.
  - The 8-bit benchmarks' baseline: `kv260_i8-5fe32857de1e.json` (37 cases, the one-row
    P4 GEMVs among them).

**Step 2 done (2026-11-26): 32 input lanes, 1 024 MAC/cycle**
(`doc/kernels/CONV_I8_RTL_KERNEL.md` §32 input lanes).
- **The grid:** 2 pixels × 16 output × 32 input channels.
  - A sweep takes a lane tile of two layout tiles; `tile_ic` stays 16.
  - Chain B (lanes 16–31) runs a cycle ahead of chain A and hands its sum over on PCOUT.
  - The weight cache's block-RAM half is in RAMB36.
  - The GEMV path is kept: the x stream sends a 64-byte beat every other cycle.
- **The interface:** registers, layouts, m_axi and the scheduler unchanged.
- **Verification:** 68 fixtures (15 new lane-split cases), random jobs over many seeds,
  six mutations caught, ConvI8RtlDsp on the chain pair.
- **Out of context:** WNS +0.014 ns at 300 MHz; 27.1 k LUT (+6.1 k), 71.5 BRAM tiles
  (+19), 50 URAM, 582 DSP (+288).
- **The int16-weight prefill** is capped at 512 MAC/cycle by its two planes.  K = 576 at
  kw 4 is 4.5 lane tiles, so `matmul_conv8.kw_for` now prefers a kw whose K / kw is whole
  lane tiles: K = 576 takes kw 2.
- **The bitstream `c22ce46493a5`** (core revision 103, gmem1 on HP3): WNS +0.063 ns;
  80.9 k LUT (69 %), 119.5 BRAM tiles (83 %), 59 URAM, 761 DSP (61 %).
- **The 8-bit benchmarks** against `kv260_i8-5fe32857de1e`: no regression (the new
  baseline `kv260_i8-c22ce46493a5.json`).
  - The convs from 32 input channels 1.73–1.90×: 3 × 3 64 ch 56² 0.915 → 0.482 ms.
  - P4 prefill 1.65–1.80×: 1536 → 576 over 256 tokens 3.58 → 1.99 ms.
  - Decode q·Kᵀ 1.47×.
  - The depthwise and few-channel convs and the GEMVs as before.

  | `c22ce46493a5` | latency | FPS | `5fe32857de1e` | int16 production |
  |---|---:|---:|---:|---:|
  | ResNet-18 | **12.55 ms** | 80 | 19.24 | 19.97 |
  | MobileNet v1 | **12.96 ms** | 77 | 18.17 | 20.52 |
  | MobileNet v2 | **10.51 ms** | 95 | 12.55 | 17.58 |
  | YOLOv5n | **36.63 ms** | 27 | 45.10 | 44.77 |
  | LeNet | 1.099 ms | 910 | 1.131 | 1.238 |
  | mnist-8 | 0.0965 ms | 10 400 | 0.097 | 0.116 |
  | SmolLM2-135M decode (kw 2) | **28.0 ms/token** | | 29.0 | ≤ 48.5 |
  | prefill 16 / 64 / 256 (kw 2) | **33 / 90 / 370 ms** | | 45 / 144 / 587 | ~83 / 100 / 400 |

  - **Gates:** every gate bit-exact: the six CNNs, SmolLM2-135M 33 / 33 at kw 4 and kw 2.
  - **kw 4 against kw 2:** decode 28.2 against 28.0 ms/token; prefill 34 / 95 / 391
    against 33 / 90 / 370 ms.
  - **The 8-bit configuration's prefill** now beats the int16 one at 256 tokens.
  - **The 135M decode profile:** the linears 18.5 ms, the LM head 3.9, attention 4.0 (the
    host softmax 1.5).
- **SmolLM2-360M on `c22ce46493a5`** (the fine-tuned checkpoint, `fmt360_i8.json`,
  regenerated with this scheduler):
  - logits bit-exact 33 / 33 on every gate prompt, a re-open identical;
  - **decode 63.2 ms/token** (with MatmulKernel8 on `9bba6431cc33`: 70.8; int16 ≤ 129);
  - **prefill 16 / 64 / 256: 72 / 217 / 882 ms** (256 tokens with MatmulKernel8: 1 855);
  - the DMA pool 439.9 MiB (422 MB of CMA at open), weight files 515 MB.
  - The decode profile: the linears 47.8 ms (315 MB of weights, 6.6 GB/s), the LM head 6.4
    (7.4 GB/s), attention 6.9, other 3.0.  Decode is bound by the weights' bandwidth.

### 11.11 The other models (2026-11-26)

Step 5 of §11.3.  **The maintainer's decisions:**
- **Moonshine first** (speech-to-text, in the chat server, the closest to the SmolLM2
  path: its `opt+i8` study passes as is, §9.7).  Then SmolVLM, V-JEPA 2 and SmolVLA (the
  ViT path), BERT, LightStereo-S and Piper.
- **The transformer models' linears take int8 activations blocked along K** (the
  phase-1 studies' `i8ob`), not W8A16.  On long sequences that is ~2× the linears' rate
  (int8 conv weights in P4's roles: one instant a tap, ~890 MAC/cycle against ~450 with
  int16 A's two planes).

**What it needs.**  In P4's roles the activations are ConvKernel8's conv weights, and the
kernel shifts blocks on its x side only.
- **ConvKernel8:** a weight-side block shift (a δ per (row, 32-element block of K)) added
  to x's.  The decode GEMVs stay W8A16: one row is bound by the weights' bandwidth, and
  int8 A gains nothing there.
- **The producers of a linear's input write int8 blocks:**
  - the row-ops unit's NORM (and the other row ops feeding linears);
  - VectorOPKernel8's activation unit (GELU);
  - ConvKernel8's P·V for o_proj (blocked y along pixels with the y pattern, fmt b3:
    there already).
- **The alternatives set aside:** per-token int8 (no RTL; SmolLM2's `i8pt` cost +4.6 %
  ppl, §10.9); activations as x in channel-major layouts (a second weight copy, every
  frontend transposed).

**The order (chosen):**
1. Moonshine W8A16 now: the study policy (the LLM's `i8a16+i8r1+i8p16+i8o16` for its
   encoder and decoder), the frontend, the gates, the board.
2. Meanwhile, ConvKernel8's weight-side block shifts (a background agent).
3. Then Moonshine's encoder linears switch to int8 blocked, the producers' block writers
   after.

**The R5 (2026-12-19).**  The weight-side block shifts put a ConvKernel8 register at 0x100,
past the R5 recorder's 60 argument words: its window is now 0x10–0x1FF, compatible with
the deployed firmware and libraries ([RPU_PLAN](RPU_PLAN.md) §11.3).

**Step 1 done: Moonshine W8A16 (2026-12-20).**  Both models on the 8-bit bitstream
`74816554c9b2` (285.714 MHz), every token id of the 200 LibriSpeech evaluation utterances
bit-exact with the specification.
- **The policy:** the study's `opt+i8a16+i8r1+i8p16+i8o16` (`asr_study.W16_POLICY`;
  `moonshine_q.QM.kmm8w` / `attention8w`), its calibrated formats
  `demo/asr/moonshine-<size>_opt_i8a16_i8r1_i8p16_i8o16_formats.json` (`asr_study.py
  formats`: the 8-bit classes from a second calibration pass over the 40 calibration
  utterances).  Int8 weights per output channel; every linear's and stem conv's int16
  input at one exponent; q / k / V and the cross caches int8 per head, rounded once from the
  int16 projections; P int16 at 2^-14 times the int8 V; P·V's int16 output at one exponent.
- **The frontend** (`src/moonshine.py` `i8`, chosen by `AXI_PLATFORM=kv260_i8` in
  `generate_asr_project.py`):
  - every linear on ConvKernel8 in P4's roles, the stem convs in its int16-x mode;
  - the attention prep on RowOpsKernel8 (K_I8);
  - `AsrCrossPrep` and `AsrCrossQ` as K_I8 COPYs, one parameter block per head;
  - q·Kᵀ and P·V on ConvKernel8 (`src/attn8.py`), the V caches not interleaved;
  - `matmul_conv8.shift_window`: a padded head's all-zero weight columns (Moonshine's
    head dim padded to 16) no longer count in the features' 7-step shift window.
- **The gates:** `test_moonshine8.py` (formats, graph, simulation = specification, the
  generated C = the simulation, the library on the host emulation = `transcribe_long`,
  the real tiny's encoder and first decode steps); the host emulation of the tiny library
  over four utterances; the int16 projects byte-identical (the synthetic model and the
  real tiny); on the board `asr_board.py`, 200 / 200 utterances for each model.

| | tiny int16 | tiny 8-bit | base int16 | base 8-bit |
|---|---:|---:|---:|---:|
| WER (board = specification) | 4.58 % | 4.60 % (204 errors) | 2.93 % | 3.00 % (133 errors) |
| `encode_128` / `_256` / `_512` / `_1024`, median ms | 60 / 120 / 242 / 578 | 44 / 87 / 174 / 471 | 108 / 206 / 439 / 961 | 79 / 152 / 309 / 835 |
| a decode step, median | 10.0 ms | 6.3 ms | 18.3 ms | 10.4 ms |
| per utterance (mean of 200, 8.4 s of audio), RTF | 626 ms, 0.074 | 430 ms, 0.051 | 1098 ms, 0.131 | 722 ms, 0.086 |
| DMA pool | 94.8 MiB | 60.1 MiB | 185.5 MiB | 111.1 MiB |
| `asr_open` warm | 0.22 s | 0.21 s | 0.40 s | 0.34 s |

- The int16 columns are ASR_PLAN §6's (bitstream `04259a7af917`, 250 MHz).  The 8-bit
  study's WERs on the same utterances equal the board's, transcript for transcript (tiny
  4.60 %, base 3.00 %; float 4.49 / 3.02 %).
- **The decode step is 37–43 % faster:** its linears are one-row GEMVs bound by the
  weights' bytes, which are halved, and the clock is 14 % faster.  The encoder is 13–30 %
  faster per bucket, the largest bucket the least.
- Not done: the host emulation of the base library (the board's 200 / 200 covers it), the
  R5 driving (the 8-bit bitstream has no R5 BSP yet), the chat server on the 8-bit
  bitstream.

**Step 2 done: ConvKernel8's weight-side block shifts (2026-12-20).**  Format bit b6: int8
conv weights blocked along K, one δ per (output channel, 32-byte block of its weight row) in
a plane at `wd` (0x100).  The accumulating DSPs take the combined code (7 − δx) + (7 − δw)
as a one-hot 2^code on the B port, as the x-side shift alone did
([CONV_I8_RTL_KERNEL](../kernels/CONV_I8_RTL_KERNEL.md) §Blocked int8 weights).  In P4's
roles these are activations blocked along K.
- **The specification:** `int8_spec.py` (`wblk_operand`, `wblk_blocks`, `matmul_wblk`,
  `matmul_ablk`, `ablk_acc_bound`, ...), checked by `test_int8_spec.TestBlockedWeights`.
- **Verified:**
  - 80 fixtures, 12 of them new, at random and fast timing;
  - 4,800 random jobs on the RTL merged with §11.12's timing fixes, 722 of them with
    blocked weights;
  - the 68 earlier fixtures and the `--perf` set cycle for cycle as before;
  - eight mutations, each caught;
  - out of context WNS +0.045 ns at 300 MHz.
- **The build:** the project's flow missed 285.714 MHz by 0.060 ns. All 426 failing
  endpoints were outside the δ logic (ConvKernel8's x loader, RowOpsKernel8,
  VectorOPKernel8), so this was placement.  Re-implemented from the same optimized netlist
  with ConvKernel8 in clock regions X1–X2 (§11.12 step 2's region) and the Explore placer, it
  closes: WNS +0.008 ns, WHS +0.010.  That is bitstream **`90bf8db25adc`** (core revision
  106; the region and the script are archived beside it).
- **On the board:**
  - `wd` reads back through the block design;
  - the six CNN gates are bit-exact, and SmolLM2-135M is 33 / 33 on all four prompts;
  - the latencies are as on `74816554c9b2`: ResNet-18 11.33 ms, MobileNet v1 / v2
    11.88 / 9.67 ms, YOLOv5n 33.87 ms, decode 24.72 ms/token, prefill 16 / 64 / 256
    30 / 80 / 332 ms;
  - the 37 benchmarks are within +0.7 % (baseline `kv260_i8-90bf8db25adc`).
- **Not yet (step 3):** nothing emits fmt b6.  The scheduler's blocked-A linears and the
  producers' block writers come next.

**Step 3: Moonshine's encoder linears on int8 blocks, rounded on load (2026-12-20).**
- **Priced first** (Verilator, ideal memory, base at 1024 rows): fmt b6's int8 A at kw 2 is
  37–47 % faster than W8A16 (q 408 821 → 248 282 cycles, fc2 1 521 079 → 937 301; kw 1
  gains nothing, kw 4 re-reads A per ow-tile of 16 pixels).  Base's encode_1024 spends about
  168 ms in its linears: ~−84 ms (−10 %).  Tiny's study with the linears over the encoder
  frames on int8 blocks of their int16 inputs (`moonshine_q.QM.kmm8w`'s `i8_eb`, the W8A16
  formats unchanged): WER 4.60 → 4.63 %.
- **The maintainer's choice: the consumer rounds** (design B), not the producers' block
  writers of the plan above.  ConvKernel8's weight loader rounds the int16 A into fmt b6's
  blocks as it reads it (fmt b5 + b6, `int8_spec.w16blk_round` / `matmul_w16blk`: per 32
  elements of K, d the largest shift in [0, 7] that keeps rne(A / 2^(8 − d)) in [−127, 127]);
  no producer RTL, no δ planes in DDR, no new tensor kind, and o_proj and the cross K / V
  get it too ([CONV_I8_RTL_KERNEL](../kernels/CONV_I8_RTL_KERNEL.md) §int16 weights rounded
  on load).
- **What rounding on load does not halve: A's bytes.**  A P4 call re-reads its A rows once
  per chunk of output rows (ConvKernel8's 65 536 accumulators hold out_w · 16 · m_tiles a
  row: base's q at 1024 rows takes 7 chunks), so at 1024 rows the int16 A's reads bound the
  call: base q 378 430 cycles (W8A16 390 709), fc2 1 496 416 (1 521 079).  At 128–256 rows
  A is read once or twice and the gain is whole: base q 32 591 at 128 rows (W8A16 52 310),
  tiny fc2 at 256 rows 111 331 (223 167).  So the scheduler splits long P4 calls into row
  pieces (`matmul_conv8.row_pieces`: the model max(MAC cycles, A's beats) plus 10 000 a
  call, within 5 % of Verilator on the Moonshine shapes, a split taken where it is ≥ 5 %
  faster): base q at 1024 rows as 2 × 352 + 320 rows, 383 k → 203 k cycles modelled.  The
  split is bit-identical and also takes W8A16's kw-4 fc2 at 512 and 1024 rows (base 2.99 M
  → 1.41 M cycles at 1024); SmolLM2's buckets (16 / 64 / 256 rows) keep one call.
- **o_proj's blocks** follow P·V's head-padded layout (tiny's head dim 36 → 48, base's
  52 → 64: the frontend's `head_map`), so the specification pads each head before rounding
  (`kmm8w`) — the blocks the kernel sees.
- **The study** (`asr_study.py study --policies opt+i8a16+i8r1+i8p16+i8o16+i8eb`, the 200
  evaluation utterances): tiny WER 4.63 % (174 / 200 transcripts as float's, teacher-forced
  top-1 0.9952), base 3.02 % (188 / 200, 0.9979); W8A16 4.60 / 3.00 %, float 4.49 / 3.02 %.  Formats
  `demo/asr/moonshine-<size>_opt_i8a16_i8r1_i8p16_i8o16_i8eb_formats.json` (the W8A16
  exponents, the policy recorded).
- **The scheduler:** `axi.numeric` `ablk` lists the MatMuls (by output) whose A is rounded
  on load; `src/moonshine.py` writes it for its encoder's six linears and the cross K / V
  where the formats' policy has `i8eb`; `matmul_conv8` takes them at kw 2 (`kw_for_blk`),
  fmt 101, the records' shift S − 1, `simulate` by `matmul_w16blk`, and refuses them where
  the platform's ConvKernel8 lacks the mode (`kernels.conv.w16blk`, `AXI_CONV_W16BLK`).
  `generate_asr_project.py` picks the `i8eb` formats where the platform has it.  The host
  emulation's ConvKernel8 models the mode.
- **Verified:**
  - `test_int8_spec.TestW16Blk` (the rule, the thresholds, a short last block, the linear
    exact against the dyadic product);
  - 86 fixtures (6 new: P4 at kw 1 / 2 / 4 with a lone last word, m-groups, int8 y; raw
    convs with padded lanes) and 486 + 680 random jobs, 113 of them rounding on load;
  - seven mutations of the loader (the threshold, ties to odd, a wrong sticky mask, saturation at
    −128, a block not closed at a run's end — the job hangs —, the code not inverted, one lane's
    maximum), each caught;
  - `test_matmul_conv8` (the simulation = `matmul_w16blk`, the C on the software kernels,
    row pieces with a short last piece, the refusal) and `test_moonshine8` (the small
    model's encoder and first logits with `i8_eb` = the specification, its encode entry's C
    = its simulation, the real tiny's = the specification); the scheduler suite, 2022 tests;
  - the tiny library (`generate_asr_project.py` with `AXI_CONV_W16BLK=1`: 268 calls in fmt
    101, pool 60.0 MiB; base 356, 110.9 MiB) on the host emulation, four utterances of
    every bucket, token ids bit-exact with the specification;
  - out of context at 300 MHz: WNS +0.021 ns, +1.7 k LUT and +2.3 k FF against step 2's
    kernel, nearly all in the weight loader, no block RAM, UltraRAM or DSP.
- **The build:** the project's flow missed 285.714 MHz by 0.015 ns (WHS +0.010): ten failing
  endpoints, all in RowOpsKernel8 (the transpose and write paths) and PoolingKernel8, none
  in ConvKernel8.  Step 2's recipe did not work this time: ConvKernel8 in clock regions
  X1–X2 with the Explore placer stalled at −0.15 ns (congestion level 5), and five post-route
  `phys_opt_design` passes on the project's result left it at −0.015 ns.  Re-placed from
  the same optimized netlist without a region, with the AltSpreadLogic_high placer, it
  closes: WNS +0.013 ns, WHS +0.008, 3,209 endpoints within 0.2 ns.  That is bitstream
  **`88c703d97c53`** (core revision 107; the scripts are archived beside it).  Two
  bitstreams in a row closed only after re-placement, so at 285.714 MHz the margin depends
  on placement, and a change to any 8-bit kernel should plan for the placer sweep.
- **On the board:**
  - the six CNN gates are bit-exact, and SmolLM2-135M is 33 / 33 on all four prompts;
  - the latencies are as on `90bf8db25adc`: ResNet-18 11.34 ms, MobileNet v1 / v2
    11.88 / 9.68 ms, YOLOv5n 33.86 ms, decode 24.73 ms/token, prefill 16 / 64 / 256
    30 / 80 / 332 ms;
  - the 37 benchmarks are within ±2 %, the largest +1.7 % (P4-576to1536; baseline
    `kv260_i8-88c703d97c53`);
  - Moonshine tiny and base with `i8eb`: every token id of the 200 utterances bit-exact
    with the specification, WER 4.63 / 3.02 % (the study's).

  | encode (median, ms) | tiny W8A16 | tiny `i8eb` | base W8A16 | base `i8eb` |
  |---|---:|---:|---:|---:|
  | 128 frames | 43.6 | 39.9 (−8 %) | 79.3 | 70.8 (−11 %) |
  | 256 frames | 87.0 | 80.1 (−8 %) | 152.4 | 135.2 (−11 %) |
  | 512 frames | 173.6 | 160.4 (−8 %) | 308.5 | 270.1 (−12 %) |
  | 1024 frames | 470.6 | 403.4 (−14 %) | 834.7 | 653.2 (−22 %) |
  | decode step | 6.28 | 6.30 | 10.39 | 10.39 |
  | RTF | 0.051 | 0.049 | 0.086 | 0.079 |

  The W8A16 columns are step 1's libraries on `74816554c9b2` (the same clock), built
  before the row pieces.  The model (`p4_cycles`, ideal memory) puts base's linears at
  1024 frames at 187 ms in one call each, 143 ms in row pieces and 74 ms rounded on load
  in pieces: about 40 % of the modelled gain at 1024 frames is the split, which W8A16
  libraries would get as well; at 128–256 frames the split changes nothing.  The board
  gains more than the model at 1024 frames (base −182 ms against −113, tiny −67 against
  −41): the int16 A's re-reads cost more against DDR than the model charges.  The
  pricing above expected base's encode_1024 at about 750 ms; it is 653.
- **Not yet:** base's host emulation was not run (the board's 200 / 200 covers it).

**The R5 and the chat server (2026-12-20).**  The 8-bit bitstream gets its R5 firmware, and
the board's chat server moves onto it with the three models that have 8-bit libraries.
- **The BSP:** the 8-bit block design packages the 8-bit kernels under the int16 kernels'
  VLNVs, so the device tree names them `xlnx,ConvKernel-1.0` and so on, while their
  drivers declared only `xlnx,ConvKernel8-1.0`: the BSP of `88c703d97c53`'s XSA bound no
  driver and gave the firmware no kernel.  The 8-bit driver generators now list both
  names (`ALSO_COMPATIBLE` in `kernels/matmul_rtl/scripts/gen_driver.py`; the int16
  drivers are byte-identical), the BSP names the kernels `XPAR_XCONVKERNEL8_0_*`, and the
  firmware's lane table takes those names too (`runtime/rpu/rpu_irq.c`): four lanes,
  VectorOP, Conv, Pool and RowOps (`0x1d`; no MatmulKernel).  The BSP of `88c703d97c53`
  was built from its XSA with the compatible strings patched (archived beside the
  bitstream, `tools/rpu/README.md`).
- **The R5 gates** on `88c703d97c53` (`rpu_board.py --mode both`, 20 runs each; the
  libraries with `--rpu r5`):
  - the six CNNs bit-exact with the A53, no interrupt missed:

    | | R5 (ms) | A53 (ms) | A53 CPU, R5 / A53 driving (ms) |
    |---|---:|---:|---:|
    | ResNet-18 | 11.10 | 11.36 | 0.51 / 2.25 |
    | MobileNet v1 | 11.69 | 11.88 | 0.53 / 5.25 |
    | MobileNet v2 | 9.63 | 9.68 | 0.56 / 5.74 |
    | YOLOv5n | 33.40 | 34.05 | 17.2 / 25.2 |
    | LeNet | 1.00 | 0.99 | 0.09 / 0.26 |

  - SmolLM2-135M and SmolLM2-360M (the fine-tuned checkpoints of §9.5 / §9.9) 33 / 33 on
    all four prompts with the R5 driving every run: 135M decode 24.41 ms/token, prefill
    16 / 64 / 256 tokens 28 / 79 / 325 ms; 360M decode 55.14 ms/token (63.2 on
    `c22ce46493a5` at 250 MHz), prefill 61 / 190 / 776 ms; CMA 174.9 / 440.4 MB;
  - Moonshine base `i8eb`: 200 / 200 bit-exact with the specification.  With the R5
    driving encode and decode, 690 ms an utterance (RTF 0.082); on the A53 660 ms
    (0.079) with the interrupt waits, 633 ms (0.075) polling.  The library's policy puts
    the encode entries on the R5 and decode on the A53 (8.3 % overhead), as for the int16
    library (ASR_PLAN §4: the encode call returns while the R5's batch still runs, so
    `encode_ms` / `decode_ms` split the total differently).  Polled waits are again 4 %
    faster than the interrupt waits on this bitstream, as for the CNNs (§11.12).
- **The chat server** (`demo/chat/doc/DEPLOY.md` §The 8-bit configuration): `deploy.py`
  takes the platform (`"platform": "kv260_i8"`: the preflight looks for the 8-bit
  design's kernels) and deploys no BERT project when `bert-squad` is not served; the
  8-bit set lives in `/root/kv260_chat_i8` beside the int16 install, and the firmware in
  `/lib/firmware/rpu_firmware_i8.elf` beside the int16 one.  Deployed on 2026-12-20:
  SmolLM2-360M (the default), Moonshine base and SmolLM2-135M resident, the R5 firmware
  running, 469 MB of CMA free; through the HTTP API the two chat models answer and
  Moonshine transcribes a LibriSpeech test utterance (10.4 s of audio) in 2.2 s on its
  first request.  Going back: the int16 bitstream and a deploy with the int16 config
  (DEPLOY.md).
- **Not yet:** Piper, BERT-SQuAD, SmolVLM, stories15M and Gemma 3 have no 8-bit libraries,
  so the server on the 8-bit bitstream serves without them and Miranda (Piper's voice)
  needs the int16 server; Moonshine tiny is not served (the int16 server served base only).
  Piper since 2026-12-21 (step 4).

**Step 4: Piper W8A16 (2026-12-21).**  `libpiper_tts.so` on the 8-bit bitstream: int8
weights per output channel, int16 activations, no new RTL.
- **Why W8A16** (`piper_study.py study`, 11 sentences against float with the same noise;
  float against float with other flow noise: 2.64 dB log-mel):

  | chunk policy | SNR mean / min | log-mel distance |
  |---|---|---|
  | int16 (`opt`) | 22.5 / 11.3 dB | 0.19 dB |
  | W8A16 (`opt+w8a16`) | 19.7 / 14.9 dB | 0.37 dB |
  | int8 activations (`opt+i8`) | 16.0 / 4.9 dB | 0.88 dB |
  | `opt+i8`, flow + stage 2 + post W8A16 | 19.3 / 14.7 dB | 0.44 dB |

- **The chunk:** the flow and HiFi-GAN convs on ConvKernel8 in its int16-x mode (by the
  platform, `src/conv8.py`); the row-ops unit's FOLD, GATE and SCALE jobs as on the int16
  platform.  The specification `piper_vits.chunk_forward(w8=True)` (`_kconv8`: the tap
  slice of a call encoded per output channel, exact sums, one rounding).
- **The text encoder** (`PiperEncoderFrontend(i8=True)`, the generator's on this
  platform; specification `encoder_forward(w8=True)`):
  - the linears W8A16 in P4's roles;
  - the K and V caches int8 per head: `VitAttnPrep` with `i8` writes them with
    RowOpsKernel8's K_I8 COPYs (the bias add rounded at `k8.h` / `v8.h`, then sat8), the
    relative keys int8 at `k8.h` as 16 more K cache rows;
  - q·Kᵀ with the q image int16 as x and the K rows as int8 weights, static keys
    (`src/attn8.py`: `x16`, fmt x = 2, one shift a call), the relative-key terms in the same
    call; the band and the softmax on the units as before, P at 2^-14; P·V with P as int16
    weights and V int8 (the V cache not interleaved);
  - its exponents `exponents.json` `"encoder8"` (`piper_study.py encoder8`,
    `encoder_exponents8`: `k8.h` / `v8.h` the finest keeping |x| ≤ 127 per head, with the
    relative keys in `k8.h`).
- **Quality** (`piper_study.py encoder8`, the 11 sentences; `study/encoder8.json`):

  | | int16 library | 8-bit library |
  |---|---:|---:|
  | durations changed against float | 5 / 1138 (0.44 %, max 1 frame) | 23 / 1138 (2.0 %, max 2 frames) |
  | log-mel distance, the encoder alone (int16 chunk) | 0.41 dB | 0.64 dB |
  | log-mel distance, encoder + chunk | 0.41 dB | 0.72 dB |
  | max \|x − float\| | 0.027 | 0.197 |

  Ablated on the encoder (rms of x − float): the int16 library 0.0009, the 8-bit one
  0.0025, its attention alone 8-bit 0.0014, with the caches int16 again 0.0024: the
  linears' int8 weights cost the most, the int8 caches little.  The end-to-end distance
  stays well inside the 2.64 dB that two float runs differ by.
- **The gates, all bit-exact:**
  - `test_piper8.py` (the random model): the chunk at four valid ranges, the encoder at
    T = 32 / 64 and four lengths each, the generated encoder C on the software kernels;
  - `tts_host_emu.py` (the real voice): the PCM of two sentences, the six encoder cases
    over every bucket (20–400 ids), the duration predictor;
  - the board (`tts_board.py`, the A53 driving, then the R5 driving every run): the same;
  - the chat server end to end (`tts_speech_check.py`, three texts through
    `/v1/audio/speech`): the board's samples equal the host's pipeline.
- **The board** (`88c703d97c53`, 285.7 MHz), against the int16 library (`04259a7af917`,
  250 MHz, RPU_PLAN §14):

  | | int16 | 8-bit |
  |---|---:|---:|
  | chunk | 148.2 ms | 117.3 ms (−21 %) |
  | RTF, 2.15 s / 6.88 s sentence | 0.138 / 0.108 | 0.109 / 0.086 |
  | encode, 400 ids | 81.3 ms | 70.8 ms (−13 %) |
  | DMA pool | 54.1 MiB | 40.5 MiB |

  The R5 driving every run gives the same times.  The library's policy puts the chunk and
  the encode entries on the R5, except `encode_32` (5.4 % overhead on a 5.0 ms
  prediction).  The scheduler's model predicted a 91.7 ms chunk: the convs' int16 x
  re-reads cost more against DDR than it charges, as for Moonshine's linears (step 3).
- **The chat server** serves `piper-lessac-medium` on the 8-bit bitstream since 2026-12-21
  (the voice in `/root/kv260_chat_i8/piper_weights`): first audio 0.35–0.66 s, RTF
  0.12–0.24 for 3.5–12.5 s of audio, bit-exact with the host.  Miranda can run against
  it again (not started).

**Step 5: BERT-SQuAD (2026-12-21).**  `bertsquad-12` on the 8-bit bitstream: int8 weights
per output column, the linears' Q8.8 input rounded into int8 blocks on load, the
attention of Piper's 8-bit encoder; no new RTL.
- **The graph** (`inference-scheduler/src/bert8.py`, `rewrite`; the demo writes it into
  `build_kv260_i8/` from the ONNX model and the formats):
  - the 73 Gemms as MatMul (+ the bias Add) in P4's roles, each in the `ablk` list
    (`kernels.conv.w16blk`, step 3); the span head padded from 2 to 8 columns, the two
    sliced back; an unannotated fixed-point A is Q8.8 to `matmul_conv8` (its
    `_one_exp`: exponent 8, an integer tensor still refused);
  - per layer `VitAttnPrep` `i8` (q + bq at f_q into the int16 q image, K and V + their
    biases into int8 caches at the per-head k8 / v8), per head `LlmAttnScores` `i8`
    (q·Kᵀ at f_l − 3: the 1/√64 is an exponent), `TtsAttnSoftmax` `vsmx` (the softmax
    unit over the n valid keys, P at 2^-14), `LlmAttnPV` `i8` (P·V at f_o) through
    ConvKernel8's y pattern into the merged rows (`LlmAttnMerge`), the o projection's input;
  - the additive mask's subgraph replaced by the host op `BertMaskLen` (n = the mask's
    ones; a SQuAD feature's mask is a prefix); the one-hot token-type MatMul a `Gather`
    (exact).
- **The specification:** `bert_study.py`'s policies `sched+vsmx+iln+w8` (int16 input) and
  `...+w8eb` (rounded on load), with `w8_calibrate` (per layer q / l / o the finest
  exponent at which twice the calibration maximum fits int16, at most 14; k8 / v8 per head
  as for `i8`); the
  formats `demo/bert_squad/bertsquad-12_w8_formats.json` (`--save-formats`, 16 calibration
  examples outside the evaluation set).
- **Accuracy** (`bert_study.py --n 60 --calib 16`, the BERT_PLAN §0 selection):

  | policy | EM / F1 | same span as float | mean max \|logit err\| |
  |---|---|---:|---:|
  | float | 93.3 / 96.5 | – | – |
  | int16 (`sched+vsmx+iln`) | 93.3 / 97.1 | 59 / 60 | 1.298 |
  | W8A16 (`...+w8`) | 95.0 / 97.1 | 59 / 60 | 1.154 |
  | rounded on load (`...+w8eb`, the library) | 95.0 / 97.1 | 59 / 60 | 1.170 |

  The 8-bit attention is finer than the int16 library's (q and the logits at their own
  exponents, P at 2^-14), which is why its logits come closer to float.
- **The gates, all bit-exact:**
  - `bert_sched_check.py` on the 8-bit platform (the scheduler's simulation against the
    specification; both variants, every DDR tensor they share);
  - `test_bert8.py`: the partition, the simulation against `...+w8eb` on a SQuAD example,
    the generated C on the software kernels;
  - the board (`deploy_and_run.py`, the first 50 examples): 50 / 50 against the
    emulation, 3 / 3 against the simulation, the A53 and then the R5 driving;
  - the chat server (`tests/board_gate.py`): the demo's 50 / 50 spans.
- **The board** (`88c703d97c53`), against the int16 library (`04259a7af917`, BERT_PLAN):

  | | int16 | 8-bit |
  |---|---:|---:|
  | per inference (the R5 driving) | 267.1 ms | 144.6 ms (−46 %) |
  | the A53 driving | | 146.2 ms |
  | EM / F1, the first 50 | 88.0 / 90.3 | 88.0 / 90.3 |
  | weights | 208 MB | 136 MB |

  The scheduler's analytic model predicted 220.7 ms (no performance model of this
  bitstream).
- **The chat server** serves `bert-squad` on the 8-bit bitstream since 2026-12-21 (the
  project in `demo/bert_squad/build_kv260_i8/`, the weights in
  `/root/bert_squad_weights_i8`): 145 ms per 256-token window, the long-document check
  EM / F1 90.0 / 94.2 (as int16) in 1.2–1.4 s for 8 windows.

**Step 6: SmolVLM-256M (2026-12-21).**  `libsmolvlm_256m.so` on the 8-bit bitstream: the
text model is the 8-bit SmolLM2 library's (`LlamaFrontend(i8=True)`, policy
`pow2+sink+p12+vsmx+rowops+drope+i8a16+i8r1+i8p16+i8o16`); the vision encoder W8A16 with
its inputs rounded into int8 blocks on load and the 8-bit attention of Piper's and BERT's
encoders; no new RTL.
- **The vision entry** (`inference-scheduler/src/vit.py` `i8`):
  - every linear on ConvKernel8 in P4's roles, the patch embedding W8A16 (its uint8 pixels
    at exponent 0), the others in the `ablk` list (step 3); the connector's three K chunks
    each a MatMul of its own, its int8 weights per column over the chunk's rows;
  - per layer `VitAttnPrep` `i8` (q at f_q into the int16 q image, K and V into int8 caches
    at k8 / vc8 per head), per head `LlmAttnScores` `i8` keys-major at the 16-bit policy's
    f_s, the softmax unit's column mode (P at 2^-14), `LlmAttnPV` `i8` at one exponent
    (pv16) through the y pattern into the merged rows;
  - no row pieces and no query-major scores (the int16 entry's, VLA_PLAN §4: MatmulKernel
    beside ConvKernel; the 8-bit attention is keys-major).
- **The specification:** `vlm_study.py`'s vision modifiers `+w8` (int16 input) and `+w8eb`
  (rounded on load), the library's `pow2+p12+vgelu+vsmx+rowops+w8eb` (`VISION_W8`):
  `VisionModel.lin_w8` / `attn_w8`, the formats `w8_vformats` (the 16-bit policy's, with
  I8Cal's k8 / vc8 per head and one exponent per linear input: x / x2 at I8Cal's, a at 8
  where the GELU unit takes it, pv16 from p and vc); `vlm_study.py formats --i8` writes both
  formats files beside the int16 ones.
- **Accuracy** (`vlm_study.py study --quick`: 6 COCO images, 48 new tokens, against float):

  | vision / text | features rel | answer top-1 | KL | text ppl |
  |---|---:|---:|---:|---:|
  | int16 / int16 (the int16 library) | 0.055 | 0.984 | 0.0037 | 23.58 |
  | `+w8` / int16 | 0.068 | 0.964 | 0.0058 | 23.58 |
  | `+w8eb` / int16 | 0.083 | 0.951 | 0.0087 | 23.58 |
  | int16 / 8-bit | 0.055 | 0.943 | 0.0151 | 24.13 |
  | `+w8eb` / 8-bit (the library) | 0.083 | 0.943 | 0.0189 | 24.13 |

  The text model's int8 weights cost most: its answers leave float's earlier (11 and 19
  tokens on the first two images against 27 and 23) and invent details (a word printed on a
  phone).  The 8-bit SmolLM2 libraries run quantization-aware fine-tuned checkpoints
  (§10.9); SmolVLM's text model is post-training quantized.
- **The gates, all bit-exact:**
  - `vlm_sched_check.py --text` on the 8-bit platform: the image features of two COCO images,
    then the prompts' logits through 16 decode steps;
  - `test_vit8.py`: the tiny ViT's partition, the simulation against `+w8eb` and `+w8`, the
    generated C on the software kernels;
  - the board (`llm_board.py`, 88c703d97c53): 33 / 33 logits vectors on both image prompts,
    the R5 and then the A53 driving.
- **The board**, against the int16 library (CHAT_PLAN §26, 250 MHz):

  | | int16 | 8-bit |
  |---|---:|---:|
  | one image (`llm_image`, the A53 driving) | 1.61 s | 1.18 s (−27 %) |
  | decode | 20.8 tokens/s | 38.5 tokens/s (26.0 ms) |
  | prefill 256 tokens | 0.39 s | 0.33 s |
  | DMA pool | 495 MiB | 290 MiB |

  The analytic model predicted 0.75 s for the vision entry (no performance model of this
  bitstream): the softmax unit's column mode over 1024 keys and the keys-major attention
  are the open part.  With the R5 driving, `llm_image` returns at once and the first
  prefill waits for it (the same total).
- **The chat server** serves `smolvlm-256m-instruct` on the 8-bit bitstream since
  2026-12-21 (`/root/kv260_chat_i8/smolvlm_weights`, `cma_mb` 320): a 48-token answer
  about an image in 4.2 s, a follow-up about the same image in 0.4 s.

**Step 7: stories15M and Gemma 3 270M (2026-12-21).**  The chat server's last two int16 models
on the 8-bit bitstream, with the 8-bit SmolLM2 libraries' Llama path (`LlamaFrontend(i8=True)`):
every linear W8A16 on ConvKernel8, int8 K / V caches, P at 2^-14, o int16.
- **stories15M** (`libstories15m.so`, policy `pow2+sink+p12+vsmx+rowops+drope+i8a16+i8r1+i8p16+i8o16`,
  the original checkpoint post-training quantized — no fine-tuning):

  | (`llm_study.py study`, against float: ppl 3.314) | ppl | top-1 held-out | KL held-out | identical |
  |---|---:|---:|---:|---:|
  | int16 (`pow2+sink+p12+vsmx+rowops+drope`) | 3.322 (+0.24 %) | 0.990 | 0.0008 | 2 / 12 |
  | 8-bit | 3.339 (+0.75 %) | 0.978 | 0.0026 | 0 / 12 |

  The stories read as float's, worded differently a little sooner.  Gates, all bit-exact:
  `llm_sched_check.py` (the four prompts with a second turn, 32 decode steps each),
  `llm_host_emu.py` (4 × 33 logits vectors, re-open identical), the board (`llm_board.py
  --reopen`, 88c703d97c53: 4 × 33 with the R5 and then the A53 driving).

  | board | int16 (b4e63457057a, 250 MHz) | 8-bit |
  |---|---:|---:|
  | decode | 5.7 / 6.3 / 6.8 ms at positions 32 / 128 / 240 | 3.75 ms (the gate's 128 steps) |
  | prefill 16 / 64 / 255 | 8 / 12 / 32 ms | 4.2 / 9.2 / 29.8 ms |
  | DMA pool (`cma_mb`) | 34.8 MiB (50) | 20.8 MiB (40) |

  Decode runs on the A53 (the R5 policy: its overhead 7.4 % of the predicted 8.2 ms; forced
  onto the R5 it takes 4.14 ms).  Served since 2026-12-21 (`/root/kv260_chat_i8/stories15m_weights`).
- **Gemma 3 270M** (`libgemma_3_270m_it.so`, policy
  `pow2+sink+p12+xf5+vc6+a10+vsmx+rowops+hprep+i8a16+i8r1+i8p16+i8o16`, post-training quantized).
  Its 256-dim heads are beyond the row-ops unit's ROPE (≤ 128), so its int16 library preps the
  attention on the host (`hprep`); the 8-bit platform needed that prep with int8 caches:
  - **`LlmAttnPrep` `i8`** (`inference-scheduler/src/llm_nodes.py`, C `llm_attn_prep8`): RoPE
    in double, K / V rounded once into the int8 caches (sat ±127, RowOpsKernel8's K_I8), q
    into ConvKernel8's int8 q image at kw = 1 (`qx[g][d][p]`, p = h'·T + t); the caches
    flushed as int16 pairs.  `LlamaFrontend(i8=True)` accepts `hprep` (prep on the host
    throughout) besides `drope`; `llm_study.py`'s `rope()` rounds q / k once at the int8
    exponents under `i8r1` without the unit (`test_attn8.py` `TestLlama8HostPrep`: the tiny
    Llama with hprep, simulation = study, generated C = simulation).
  - **The study's LM head in row pieces** (`Model.lin8`, `LM8_ROWS` = 128): a 1024-row
    window over 262 144 columns took 32.7 GB and the OOM killer; in pieces 24.6 GB, the
    stories15M study identical (metrics and texts).

  | (`llm_study.py study`, against float: ppl 36.748) | top-1 prompts / held-out | KL held-out | ppl | identical |
  |---|---:|---:|---:|---:|
  | int16 library (CHAT_PLAN §31) | 0.966 / 0.971 | 0.0063 | 37.037 (+0.79 %) | — |
  | 8-bit | 0.862 / 0.890 | 0.073 | 36.568 (−0.49 %) | 2 / 12 |

  Within the perplexity gate, but the KL is 12× the int16 library's (SmolLM2-135M before
  fine-tuning: 0.018, §9.5): the answers keep float's facts (the capital, Jane Austen,
  17 + 25, the prime test) and leave its wording within about ten tokens; the word problem
  comes out right (6 apples, where float stops at 8); the sky's answer loses "Rayleigh".
  The library served since the evening is the equalized, fine-tuned checkpoint below (KL
  0.028).

  Gates, all bit-exact: `llm_sched_check.py` (factual with a second turn, summarise,
  multi-turn, long-summary — 652 tokens through the sliding window), `llm_host_emu.py`
  (5 × 33 logits vectors, re-open identical), the board (5 × 33 with the R5 and then the A53
  driving).  `llm_lib_check.py` reported `ok: false` on its CMA rule (14 MB short after a
  close): the page cache of the 611 MB of weights in CMA pages — after a cache drop CmaFree
  was back at 1406 MB, above where the session began.

  | board | int16 (b4e63457057a, 250 MHz) | 8-bit |
  |---|---:|---:|
  | decode (the R5 driving) | 87.7 ms / token | 47.7 ms / token (A53: 49.3) |
  | prefill 16 / 64 / 256 | 137 / 178 / 565 ms | 70 / 146 / 503 ms |
  | the 652-token prompt | 1.61 s | 1.44 s |
  | `llm_open` cold / warm | 58 s / 1.7 s | 42 s / 1.3 s |
  | DMA pool (`cma_mb`) | 548 MiB (680) | 307 MiB (340; 294–320 MB measured) |
  | weight files | 846 MiB | 611 MiB |

  Served since 2026-12-21 (`llm_models.gemma-3-270m-it` with `project`
  `build/llm_project_gemma_3_270m_it_i8`, `weights_dir`
  `/root/kv260_chat_i8/gemma_3_270m_it_weights`): "The capital of France is Paris." after
  the cold open, the word problem's 60 tokens in 3.4 s.  With it the 8-bit chat server
  serves all eight models of the int16 one.

**Step 7, continued: Gemma 3's attention equalized and fine-tuned (2026-12-21).**  The
post-training quantized Gemma's KL (0.073) is mostly its attention's:
- **Where.**  The 8-bit policy with the attention at 16 bits (`…+i8a16+i8lin`: only the
  linears W8A16) has KL 0.019 and top-1 0.946 / 0.936 (prompts / held-out).  So the int8
  weights cost a quarter of the loss, and q / K / V rounded to int8 with one exponent per
  head (`i8r1`) the rest.
- **Why.**  After Gemma's q / k norms a few channels per head are much larger than the
  rest.  On the calibration text the largest |k| channel is 2^3.1 times the median one on
  average (2^5.0 in layer 11), |q|'s 2^2.0.  With one exponent per head, the typical key
  channel keeps three bits fewer than int8's range.
- **Equalization, `demo/chat/scripts/llm_equalize.py`.**  q·k is unchanged when channel c of
  q is multiplied by α_c and channel c of k divided by it.  With α_c a power of two, equal on
  RoPE's channel pairs (c, c + 128) and folded into the norms' scales (shared by the heads),
  the float model is exactly the same: the logits on four calibration windows changed by 0.
  α_c = 2^round(log2(max |k_c| / max |q_c|) / 2), from 2^−2 to 2^+4.  The typical key channel
  then loses 2.1 bits (q 1.9), and the calibrated K cache exponents rise by up to 2.  The
  tool writes the checkpoint in fp32; formats, fine-tuning and the library follow as for
  any checkpoint.  It handles models with q / k norms (Gemma 3; Qwen3 by the same rule,
  untried) and refuses the others.
- **Fine-tuning, `llm_qat.py --a16`.**  The student now follows the policy the 8-bit
  libraries run:
  - every linear's input int16 at its class's one exponent; the o input's is P·V's, the
    minimum over channels of p − 8 + vc;
  - q / K / V int8 per head in [−127, 127], rounded once; P int16 at 2^−14;
  - the LM head W8A16.

  Changes for Gemma:
  - the sink token comes from the formats (`sink_token`: Gemma's `<bos>`; SmolLM2's older
    formats lack it and keep `<|im_start|>`), and the texts are tokenized without special
    tokens;
  - the frozen head is quantized once and applied in vocabulary pieces (262 144 × 640 is
    0.67 GB a copy at fp32);
  - the evaluation's logits are taken in row pieces.

  2.28 GiB on the GTX 1050.  The SmolLM2 runs are unchanged (`--a16` off: the blocked `i8ob`
  student).  1000 steps of top-64 KL to the float teacher on WikiText-2 train, 8 × 128 tokens
  a step, AdamW on the CPU: about 4 s a step alone (65 min; 1 h 40 min with a study running
  beside it), after 14–16 min for the teacher's top-64.
- **Judged against the original float, `llm_study.py study --ref-assets`.**  This new option
  takes the float reference (its answers, log-probabilities and ppl) from another
  checkpoint.  The fine-tuned model's own float moved: ppl 35.47 against the original's
  36.75, where SmolLM2-135M's stayed within 0.03 % (§9.5).  So its own float is not the
  yardstick.

| (`llm_study.py study`, the 8-bit policy, against the original float: ppl 36.748) | top-1 prompts / responses | top-1 held-out | KL held-out | ppl | identical |
|---|---:|---:|---:|---:|---:|
| int16 library (CHAT_PLAN §31) | 0.966 / — | 0.971 | 0.0063 | 37.037 | — |
| post-training quantized (above) | 0.862 / 0.916 | 0.890 | 0.073 | 36.568 | 2 / 12 |
| linears only at 8 bits (`i8lin`, an ablation) | 0.946 / 0.964 | 0.936 | 0.019 | 36.946 | 3 / 12 |
| equalized | 0.889 / 0.945 | 0.902 | 0.044 | 37.027 | 3 / 12 |
| fine-tuned | 0.880 / 0.919 | 0.910 | 0.051 | 34.510 | 3 / 12 |
| **equalized, then fine-tuned** | **0.913 / 0.955** | **0.930** | **0.028** | **35.088** | **3 / 12** |

- **Fine-tuning alone** helps mostly on its own training text: held-out top-1 0.890 → 0.910
  and ppl below float's, but chat answers barely move (0.916 → 0.919).
- **Equalization alone** helps the chat answers most (0.945).
- **Both together** cut the KL 2.6× and are the best on every measure.  The ppl below float's
  is WikiText-2 again (the training text's domain), not a better model.
- **The answers** keep the facts: Paris, Jane Austen, 17 + 25 = 42, "Rayleigh scattering".
  The prime test matches float for 71 of 128 tokens, and the word problem gets 6 apples,
  where float stops at 8.

The library (`generate_llm_project.py --assets <the checkpoint> --formats <its formats>
--allow-name-mismatch`) is unchanged in size: a 307.1 MiB pool and 639 MB of weight files.
Gates, all bit-exact:
- `llm_sched_check.py`: the five conversations, 652 tokens through the sliding window;
- `llm_host_emu.py`: 5 × 33 logits vectors, re-open identical;
- the board (88c703d97c53): 5 × 33 with the R5 and then the A53 driving.

`llm_lib_check.py`'s CMA rule fails as above (the page cache of the weights).  The timings
are the post-training library's: decode 47.7 ms / token with the R5 driving (A53: 49.4),
prefill 16 / 64 / 256 in 70 / 144 / 499 ms.

Served since the evening of 2026-12-21, in place of the post-training library (same
`llm_models` entry).  Through the API, greedy without the server's default penalties
(`repetition_penalty` 1.0, `dry_multiplier` 0) gives the study's answers: 6 apples, the
sky's bulleted Rayleigh answer.  With the defaults (1.1 and 0.8, even at temperature 0) the
word problem comes out as 8 apples, as float's does.  The pipeline:
1. `llm_equalize.py ASSETS EQ`;
2. `llm_study.py formats --assets EQ --base <the 8-bit policy> --out F.json`;
3. `llm_qat.py EQ F.json OUT --a16 --train-text wikitext2_train.txt --topk 64 --optim adamw-cpu
   --seq 128 --accum 8`;
4. `llm_study.py study --assets OUT --ref-assets ASSETS`;
5. `llm_study.py formats --assets OUT ...`, and the library from OUT.

**Step 8: Qwen3-0.6B (2026-12-23).**  A ninth chat model, new to the stack, ported straight
to the 8-bit configuration ([CHAT_PLAN §33](CHAT_PLAN.md#33-qwen3-06b-on-the-8-bit-configuration-2026-12-23)).
The 8-bit policy above loses its keys — QK-norm leaves channels too uneven for one int8
exponent per KV group (KL 0.62 against float) — so its K cache stays int16: the policy
modifier `i8k16` (RowOpsKernel8's ROPE writes k as int16, q·Kᵀ on ConvKernel8 with the cache
as int16 weights, format b5; no bitstream change).  KL 0.019, perplexity 18.89 against
float's 18.59 on the original checkpoint; `libqwen3_0_6b.so` bit-exact in the simulation, on
the host emulation and on the board with the R5 and with the A53 driving: 90 ms per token,
prefill 16 / 256 in 99 / 1024 ms, pool 764 MiB (`cma_mb` 818).  Since 2026-12-24 its library
holds 2048 positions, for the thinking mode, with no bitstream change: the V cache
interleaved by 2 (P·V's in_ch, keys / 2 ≤ 1024), q·Kᵀ in key ranges of 1280 (out_ch), and a
prefill's softmax beyond 1024 keys on the A53 (the unit's column mode stops at 1024); bit-exact
on the board, pool 855 MiB (`cma_mb` 912).  Since 2026-12-26 the library is generated for 4096
positions (the V cache interleaved by 4, four q·Kᵀ key ranges; pool 1035 MiB, `cma_mb` 1101;
KL against float flat at 0.023–0.025 from 1024 to 4096 positions); bit-exact in the
simulation (after the gate's memory pass, CHAT_PLAN §32.3), on the host emulation and on the
board with the R5 and with the A53 driving (2026-12-27): 88–97 ms per token at positions 15–176,
258–263 ms at positions 3955–3986, 57 s to prefill 3954 tokens; served since 2026-12-27,
beside stories15M alone.

### 11.12 Timing: what "A 950 MHz SIMT Soft Processor" suggests (2026-12-02)

Langhammer, Baeckler and Bozman, ACM TRETS 19(3), article 33, August 2026 [37]: an integer
SIMT soft processor (16 lanes) at 950+ MHz on Agilex 7, limited only by the DSP block; then
10–30 copies stacked along the DSP columns at 930+ MHz.  It is about clock rate and
placement, not numerics.

**The paper's lessons:**
- **Up to ~800 MHz** RTL matched to the fabric closes: the resource ratios of a clock region,
  the pipeline depth between the hard-block columns.  Above it the wires decide; one more
  100 ps wire costs a lot.
- **A block that closes alone can fail when replicated.**  Their 32-bit LUT barrel shifters
  closed 1 GHz alone and ~850 MHz in a 16-lane SM (the 8- and 16-bit levels span LABs).
  - The fix: the shift in the DSP multiplier, x × one-hot 2^s.
  - Right shifts by bit reversal; arithmetic ones OR the unary leading ones in.
- **Floorplanning:**
  - an unconstrained compile, then a region as tall as the DSP column;
  - swept in width and position, five seeds each.  A region can be too wide as well as too
    narrow;
  - 10 copies unconstrained 846 MHz, in regions 958.
- **Small rules:**
  - datapath delay registers without reset;
  - no shift-register → memory replacement (slower);
  - control decoded into a register delay chain, so the controller can be placed anywhere;
  - the end-of-instruction flag computed a cycle early and registered;
  - the clock from a PLL: long M20K columns failed minimum pulse width near 900 MHz on a
    pin clock.

**Where the 8-bit build stands** (`c22ce46493a5`, its routed timing report): WNS
+0.063 ns at 250 MHz, and the ten worst paths are 85–97 % wire.

| path | logic levels | wire |
|---|---:|---:|
| ConvKernel8 weight-cache address `wa1 → wa_q[m][0]` (`cv8_engine.sv`: one register, a copy per column) | 0 | 3.48 ns |
| VectorOPKernel8 register write `wdata_q → a_reg` | 0 | 3.45 ns |
| ConvKernel8 x loader read pointer → `rbw_addr` | 3 | 3.04 ns |
| RowOpsKernel8 `is_xpose → ga_reg` | 1 | 3.40 ns |

At 250 MHz the design is where the paper's is at 1 GHz: wires, not logic, set the clock.

**Already in the design:**
- **The shift in the multiplier:** ConvKernel8's accumulating DSPs take the block shift as
  a one-hot `2^code` on B (§10.6, `cv8_mac_chain.sv`).
- **The kernel clock from an MMCM** (`clk_wiz_0`).
- **Register trees to the DSP / BRAM / URAM columns, and timing judged in context**
  (`doc/plans/FMAX_250_PLAN.md`).

**What to adopt, in order:**
1. **Shorten the wires.**  Neither change touches a register map or the scheduler.
   - A second level in the weight-cache address tree: a copy per column group, each leaf
     next to its BRAM column.
   - A register stage on VectorOPKernel8's and RowOpsKernel8's register writes, the Start
     delayed by the same stage (those registers are read only after Start).
   - This gives margin and comes before any of the steps below.  `cv8_engine.sv` holds the
     stopped weight-δ work (§11.11 step 2): finish it or set it aside first.
2. **A pblock per kernel on the DSP / BRAM / URAM columns, with a small sweep.**
   - ConvKernel8 first: its 576 DSPs are 46 % of the device's.
   - Vivado has no placer seed: `place_design` directives (Explore, ExtraNetDelay_high,
     AltSpreadLogic_*) play the seeds.
   - One Vivado at a time on the dev PC: a few nights of builds.
3. **A faster kernel clock.**  ConvKernel8's two 128-bit read ports at 250 MHz carry at most
   8.0 GB/s, and the GEMV stream reaches 6.6–7.4 GB/s (83–93 %).
   - 360M decode (63.2 ms/token, bound by the weights' bandwidth, §11.10) gets faster only
     with a faster port clock or a third read port.
   - At 300 MHz the cap is 9.6 GB/s, if DDR and the PS ports keep up (their rating: DS925).
   - Every kernel and the interconnect must then close 3.33 ns: steps 1–2 first.
4. **ConvKernel8's DSPs at twice the clock** (the paper's citation of FGPU, which
   double-clocks its DSPs and BRAMs; AMD's DPU does the same on Zynq UltraScale+, PG338).
   - The same 576 DSPs: 2048 MAC per 250 MHz cycle.
   - The weight-cache reads stay the same if the second pass takes two more pixels with the
     same weights; the line buffer must deliver twice the pixels.
   - More MACs without more BRAM / URAM (83 % / 92 % used), but the largest and riskiest
     step: the DSP chain must close 2 ns.
   - The upper bound: ResNet-18's 1.82 GMAC take 7.1 ms at 1024 MAC/cycle against
     12.55 ms measured, so at most ~3.5 ms saved; decode gains nothing.
   - First the conv cycle model: how much of each model's time is MAC-bound.
5. **Smaller checks:**
   - delay chains ending on a long wire end in a flip-flop, not an SRL
     (`srl_style = "reg_srl_reg"`: Vivado's form of the paper's no shift-register
     replacement);
   - ConvKernel8's end-of-sweep flags a cycle early, if its controller's enables ever become
     critical (none is among the ten worst now);
   - the planned block writers (NORM, GELU; §11.11) shift in DSPs if they need per-lane
     shifts: 487 DSPs are free.

**Progress (2026-12-19; branch `int8-timing` from 8d37cf7, a worktree: the stopped weight-δ
work stays in the main tree, untouched):**
- **The wall behind the worst paths** (every path of `c22ce46493a5` within 0.6 ns,
  `get_timing_paths -unique_pins`): within 0.4 ns ConvKernel8 590 endpoints, RowOpsKernel8
  197, VectorOPKernel8 93, PoolingKernel8 51.  Counted against 3.33 ns all of them would
  fail, but the tools close most of them when aimed at a faster clock (step 3 below).
- **Step 1 done** (core revision 104, the four 8-bit kernels; no register map, scheduler or
  latency change):

  | path family (`c22ce46493a5` slack) | change |
  |---|---|
  | ConvKernel8 `wa1 → wa_q` (+0.063) | the root and its 4k delay line a copy per column group (NG = 4) |
  | ConvKernel8 x loader FIFO → `rbw_addr` (+0.108, 3 levels) | one more write stage: the address, data and counts once, then the per-bank copies |
  | ConvKernel8 bias RAM `w_addr` (+0.117) | a copy per bias RAM |
  | ConvKernel8 drain `fr_d[4].v` → `d_hold` CE (+0.175, 544 FFs) | 8 enable copies |
  | VectorOPKernel8 `wdata_q → a` (+0.126) | the argument registers a cycle later from a second copy of the write (a write is ≥ 3 cycles, so it lands before the next one, ap_start's too) |
  | RowOpsKernel8 `is_xpose → ga` (+0.147) | the op class copied in T_CFG1 for `ld_g` |
  | RowOpsKernel8 `j_aux → k_smask` (+0.152) | from FOLD's own copy of s, every cycle |
  | PoolingKernel8 `ohs → j_rows` (+0.164, 8 levels) | the sum registered in T_PB before the clamp |

  - Verilator: the four testbenches (VectorOPKernel8 536, RowOpsKernel8 664, PoolingKernel8
    271 jobs; ConvKernel8's fixtures + random), ConvI8RtlDsp, lint; ConvKernel8's ideal-memory
    benchmarks within 3 cycles of `c22ce46493a5`'s RTL.
  - **The bitstream `519a56adc977`:** WNS **+0.085 ns** (+0.063), WHS +0.010.  Every family
    above is gone; within 0.4 ns VectorOPKernel8 14 endpoints (93), PoolingKernel8 34,
    ConvKernel8 658, RowOpsKernel8 289 — the placement moved, and the new worst are wires
    again (the patch tree `s_g → pd`, the weight cache's write address, the new `hv` copies).
  - **On the board:** the six CNN gates bit-exact, SmolLM2-135M 33 / 33 on every prompt;
    ResNet-18 12.54 ms, MobileNet v1 / v2 12.99 / 10.55, YOLOv5n 36.66, decode 28.04
    ms/token, prefill 33 / 90 / 369 ms — `c22ce46493a5`'s; the 37 benchmarks within ±2 % of
    its baseline (`compare_perf.py`: PASS).
- **Where the kernels sit** (`519a56adc977`; the device is 3 × 4 clock regions: DSPs in
  columns X0 and X1, 144 a region, 24 in X2; BRAM in X1 and X2; URAM in X2 only):
  ConvKernel8 spans all 12 regions — its weight cache's UltraRAMs in X2, most of its DSPs in
  X0, two region widths apart.  X1 and X2 hold 672 DSPs, enough for its 582.
- **Step 2 done: no gain.**  Six placements of step 1's optimized netlist, each through
  `phys_opt` / `route` / post-route `phys_opt` at AggressiveExplore (non-project mode):

  | ConvKernel8 pblock | `place_design` directive | WNS (ns) |
  |---|---|---|
  | none (`519a56adc977`, the project build) | ExtraTimingOpt | +0.085 |
  | none | Explore | +0.048 |
  | none | ExtraNetDelay_high | +0.107 |
  | none | AltSpreadLogic_high | +0.085 |
  | `CLOCKREGION_X1Y0:X2Y3` | ExtraTimingOpt | +0.057 |
  | `CLOCKREGION_X1Y0:X2Y3` | Explore | +0.100 |
  | `CLOCKREGION_X1Y0:X2Y3` | ExtraNetDelay_high | +0.027 (169 min) |

  - The directives alone move WNS by 0.06 ns; the pblock averages +0.061 against +0.080
    without.  The spread is the placer's, not the pblock's: no new bitstream from it, and
    the project's directive stays.
- **Step 4's bound measured** (ResNet-18's convs one at a time in the Verilator bench, ideal
  memory, i8b): 9.26 ms at 250 MHz, of which 7.23 ms pure MACs at 1024 a cycle.  The 3 × 3
  convs run at 92–95 % of the grid (stage 4's at 72–74 %), the 1 × 1 downsamples at 35–40 %.
  Twice the MACs would save at most 3.6 ms of the board's 12.55.
  - **A cheaper find:** the stem (4 × 4 over the s2d image's 12 channels, padded to 32 lanes)
    runs at 37 %: 1.63 ms, the most expensive layer.
- **Step 5:** nothing to do.  One path within 0.6 ns starts at an SRL (VectorOPKernel8's
  softmax, +0.435 ns), and no end-of-sweep flag is near critical.
- **Step 3's port side:** DS925 rates the PS-PL AXI interfaces at 333 MHz [38].  A kernel at
  250 MHz with 256-bit ports and a clock / width converter to each 128-bit PS port at 333 MHz
  would carry 5.3 GB/s a port (4.0 now) without closing the kernels at 3.3 ns, but
  ConvKernel8's GEMV path would have to take 64 bytes a cycle (32 now).
- **Step 3 done: the kernel clock at 285.714 MHz** (the MMCM ×10 / 3.5 from PL0; the
  bitstream `74816554c9b2`, core revision 105, branch `int8-timing`; the 8-bit
  configuration's clock since 2026-12-19, the maintainer's decision):
  - **What-ifs first** (step 1's netlist, ExtraTimingOpt, the clock tightened by setup
    uncertainty): aimed at 300 MHz, WNS −0.080 ns, 573 endpoints failing in ~130 path
    families across all four kernels and the interconnect (RowOpsKernel8's burst generators
    and sigmoid-table UltraRAM reads, ConvKernel8's DSP chain and x loader, ...): 300 MHz is
    a second, larger pass.  Aimed at 285.7 MHz, WNS −0.022 ns, 21 endpoints in five
    families.
  - **The five families fixed by four changes** (Verilator, lint, DSP check pass; ConvKernel8 and PoolingKernel8
    cycle-identical in the ideal-memory benchmarks, RowOpsKernel8 +0.003 %):

    | path family (slack at 285.7 MHz) | change |
    |---|---|
    | RowOpsKernel8 read port's output FIFO → TRANSPOSE tile banks, NORM's DSPs (−0.022) | the FIFO's head in a register (`ro8_fifo` OREG): a word reaches the output a cycle later, still one a cycle |
    | ConvKernel8 `jx16` → the patch FIFO's write data (−0.020) | the padding lane registered beside `r_lo`, a copy per pixel of the pair |
    | ConvKernel8 `q_x` → the x loader's `araddr` (−0.014, 12 levels) | a run's second burst (split at 4 KiB) from `i_waddr` registered: `{i_waddr[WA-1:8] + 1, 8'd0}` |
    | PoolingKernel8 `h_len1` → the run register's load enable (−0.012) | the issue reads `space >= 15` (the longest burst), registered beside `space`: it waits only when the 256-word FIFO is almost full |

  - **The build:** WNS **+0.017 ns**, WHS +0.010 (3.5 ns).  The margin is thin: ~700
    endpoints within 0.2 ns; the worst are PoolingKernel8's tile arithmetic (10 levels),
    RowOpsKernel8's sigmoid tables (UltraRAM straight into the lanes) and its burst
    generator.
  - **The scheduler:** `kv260_i8.json` names the clock (`"kernel_mhz": 285.714`), and
    `cost_model.kernel_mhz()` converts the cycle estimates with it — the predicted call
    times of the A53's early wake and the R5 policy (`AXI_KERNEL_MHZ` overrides; the int16
    platform names none: 250).  At 250 MHz's predictions the A53 would sleep 14 % past
    the end of every compute-bound call.  The board's libraries and gates were generated
    at 285.714.
  - **On the board:** the six CNN gates bit-exact, SmolLM2-135M 33 / 33 on every prompt, the
    37 benchmarks passed.  Against `519a56adc977` (250 MHz, the A53's interrupt waits):

    | | 250 MHz | 285.7 MHz | polled |
    |---|---|---|---|
    | MNIST convnet | 0.0974 | 0.0876 (−10 %) | 0.0837 |
    | LeNet | 1.098 | 0.980 (−11 %) | 0.954 |
    | ResNet-18 | 12.54 | 11.34 (−9.6 %) | 10.99 |
    | MobileNet v1 / v2 | 12.99 / 10.55 | 11.85 / 9.65 (−8.7 / −8.5 %) | 11.56 / 9.44 |
    | YOLOv5n | 36.66 | 33.94 (−7.4 %) | 32.85 |
    | 135M decode (ms/token) | 28.04 | 24.75 (−11.7 %) | — |
    | 135M prefill 16 / 64 / 256 | 33 / 90 / 369 | 30 / 80 / 333 (−10 %) | — |

    - The benchmarks: every call bound by the kernel or its ports −11.5 to −12.5 % (the
      clock's −12.5 %), the DDR-bound ones unchanged — PoolingKernel8 (0.86 GB/s, ±0.9 %),
      VectorOPKernel8's int16 ADD (7.9 GB/s), the 49152-column GEMV (12.2 ms).
    - Decode's linears 18.47 → 15.49 ms, the LM head 3.85 → 3.83.
    - The polled runs are 3–4 % faster than the interrupt waits (at 250 MHz no polled
      8-bit run exists to compare with): the 8-bit predictions are worth a look.

**Not for this design:** the instruction set, thread scaling, predicates, the virtual banked
shared memory (FFTs) and the long-column clock problem, which appears only near 900 MHz.

## Sources

[1] https://docs.amd.com/v/u/en-US/wp486-deep-learning-int8 ·
[2] https://www.edge-ai-vision.com/2016/11/deep-learning-with-int8-optimization-on-xilinx-devices/ ·
[10] Jacob et al., https://arxiv.org/pdf/1712.05877 ·
[11] https://developers.google.com/edge/litert/performance/quantization_spec ·
[12] Krishnamoorthi, https://arxiv.org/pdf/1806.08342 ·
[13] Nagel et al., https://arxiv.org/html/2106.08295v1 ·
[14] TQT, https://arxiv.org/html/1903.08066v3 ·
[16] OCP MX, https://arxiv.org/html/2310.10537 ·
[17] FP8 vs INT8, https://arxiv.org/html/2303.17951 ·
[19] SmoothQuant, https://arxiv.org/html/2211.10438 ·
[20] ZeroQuant, https://arxiv.org/html/2206.01861v1 ·
[27] EfficientQAT, https://arxiv.org/html/2407.11062 ·
[28] LLM-QAT, https://arxiv.org/html/2305.17888 ·
[36] https://vitisai.docs.amd.com/projects/gen2/en/latest/docs/model_quantization/model_quantization.html ·
[37] Langhammer, Baeckler, Bozman, A 950 MHz SIMT Soft Processor, https://doi.org/10.1145/3811540 ·
[38] AMD DS925, PS performance characteristics (the PS-PL AXI interfaces: 333 MHz), https://docs.amd.com/r/en-US/ds925-zynq-ultrascale-plus/Processor-System-PS-Performance-Characteristics
