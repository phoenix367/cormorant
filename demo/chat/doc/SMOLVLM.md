# Chat about images — SmolVLM

`smolvlm-256m-instruct` answers questions about images (CHAT_PLAN §22,
§23).  It is SmolVLM-256M-Instruct: a SigLIP-style vision encoder, an
Idefics3 connector and a small text model.  All three run on the FPGA
kernels and the board's A53 cores, from one library, `libsmolvlm_256m.so`.

- **Timing.**  The vision encoder takes 1.6 s per image at 250 MHz with its GELUs on VectorOPKernel's activation unit and its attention softmax on the softmax unit (2.2 s with the softmax on the host before SOFTMAX_PLAN; 2.3 s with the GELUs on the host before OFFLOAD_PLAN; 3.4 s at 100 MHz, 3.9 s before the RTL ConvKernel: CHAT_PLAN §24, CONV_RTL_PLAN, FMAX_250_PLAN),
  then text comes at ~20 tokens/s.  A follow-up question about the same
  image reuses its encoding, so its first token comes after ~0.4 s.
- **Images.**  Each image becomes one 512 × 512 tile (67 prompt tokens).
- **Delivery.**  Images are sent as OpenAI `image_url` parts with base64
  data URLs; the server fetches nothing from the network.
- **Text-only models** answer an image with 400 `images_not_supported`.

## Install

```bash
cd demo/chat
../../.venv-export/bin/python scripts/vlm_study.py fetch     # checkpoint + COCO images (pinned hashes)
../../.venv-export/bin/python scripts/vlm_study.py formats   # text + vision exponents (~3 min)
$PY scripts/generate_llm_project.py --model-name smolvlm-256m-instruct
                                          # -> build/llm_project_smolvlm_256m (~110 s, 3.3 GiB RAM)
$PY deploy.py --stop                      # the server owns the FPGA
$PY scripts/llm_board.py --project build/llm_project_smolvlm_256m --install-only
                                          # -> <dir>/lib/libsmolvlm_256m.so, /root/smolvlm_256m_weights
                                          # (--remote-dir / --weights-dir as for SmolLM2)
```

`.venv-export` is the study environment described in
[Generative chat](SMOLLM2.md#install-smollm2-135m); `$PY` is the
scheduler's venv, `../../inference-scheduler/.venv/bin/python`.

**Enable it:**
1. Add `"smolvlm"` to `server.backends` in `chat_config.json`.  The
   `smolvlm` block sets the library, the tokenizer and `cma_mb` (550).  The
   `smollm2` block's sampling defaults apply.
2. The board needs `python3-pil` (Pillow) to decode images.
3. Run `deploy.py`.

**The board gate.**  To check the library on the board — image prompts,
logits against the simulation — first compute the reference on the host,
`$PY scripts/vlm_sched_check.py --text` (the gate's prompts, pixels and
logits; ~7 min and ~9 GB of RAM), then run the same command without
`--install-only`:
`$PY scripts/llm_board.py --project build/llm_project_smolvlm_256m`.

## Sending images

**With `chat.py`**, `--image` attaches a picture to the first question, and
`/image FILE` in the REPL to the next message:

```bash
python3 chat.py --url http://<board>:8000/v1 --model smolvlm-256m-instruct --image photo.jpg \
    -q "What is in this image?"
python3 chat.py --url http://<board>:8000/v1 --model smolvlm-256m-instruct   # then: /image photo.jpg, and ask
```

**With any OpenAI client**, put an `image_url` part next to the text part
of a user message:

```json
{"model": "smolvlm-256m-instruct",
 "messages": [{"role": "user", "content": [
     {"type": "text", "text": "What is in this image?"},
     {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]}]}
```

The request body may be up to 32 MB when an image model is served
(`--max-body-mb`).

## Against the CPU

2026-10-19, CHAT_PLAN §26: onnxruntime 1.23.2 on the board's four Cortex-A53
cores against the FPGA, on the same board.  The CPU runs the pinned
revision's own ONNX exports (the vision encoder with its connector, the
token embedding and the decoder; fp32) and their int8 dynamic quantisation.
It uses the same two COCO images, questions and timing as `llm_board.py`
([`tools/cpu_baseline`](../../../tools/cpu_baseline/README.md)):

| engine | one image (`llm_image`) | decode | prefill 256 tokens |
|---|---:|---:|---:|
| **FPGA** | **1.61 s** | **20.8 tokens/s** | **0.39 s** |
| onnxruntime fp32 | 14.31 s (8.9× slower) | 8.6 tokens/s (2.4×) | 4.02 s (10.2×) |
| onnxruntime int8 | 10.36 s (6.4×) | 18.5 tokens/s (1.1×) | 2.70 s (6.9×) |

The vision encoder and the prefill are compute, and there the FPGA stays
6–10× ahead.  Decode streams the weights, and the CPU's int8 comes close.
int8 answers both images differently from the float model, from the first
and the sixth token.  The FPGA's answers equal the float model's for their
first 23 and 27 tokens.

## The 8-bit configuration

On the 8-bit bitstream (`88c703d97c53`, [INT8_PLAN](../../../doc/plans/INT8_PLAN.md)
§11.11 step 6; [the server's 8-bit setup](DEPLOY.md#the-8-bit-configuration)) the library
runs int8 weights: the text model as the 8-bit SmolLM2's, the vision encoder's linears with
their input rounded into int8 blocks on load, int8 K / V caches.

```bash
cd demo/chat
../../.venv-export/bin/python scripts/vlm_study.py formats --i8   # the 8-bit formats (~10 min)
AXI_PLATFORM=kv260_i8 $PY scripts/vlm_sched_check.py --text       # simulation == study, bit for bit
AXI_PLATFORM=kv260_i8 $PY scripts/generate_llm_project.py --model-name smolvlm-256m-instruct \
    --driver-dirs "$DD" --out-dir build/llm_project_smolvlm_256m_i8   # the four 8-bit drivers
AXI_PLATFORM=kv260_i8 $PY scripts/llm_board.py --project build/llm_project_smolvlm_256m_i8 \
    --remote-dir /root/kv260_chat_i8 --weights-dir /root/kv260_chat_i8/smolvlm_weights
```

| | int16 | 8-bit |
|---|---:|---:|
| one image (`llm_image`) | 1.61 s | 1.18 s |
| decode | 20.8 tokens/s | 38.5 tokens/s |
| prefill 256 tokens | 0.39 s | 0.33 s |
| DMA pool (`cma_mb`) | 495 MiB (550) | 290 MiB (320) |

The answers leave the float model's sooner than the int16 library's and invent more
details: the text model's int8 weights are post-training quantized (the 8-bit SmolLM2
libraries run fine-tuned checkpoints).

## Memory and other models

The SmolVLM pool is 495 MiB (`cma_mb` 550 with the image buffer).  Under
`--resident auto`:
- **Beside BERT:** it stays loaded.
- **Beside SmolLM2-135M:** only when the CMA is not fragmented.  Otherwise
  its load fails and is retried after evicting SmolLM2-135M.
- **With SmolLM2-360M:** they swap.

So the board serves it next to both SmolLM2 sizes and BERT (CHAT_PLAN §23),
loading it on demand when needed.

See [Several models on one FPGA](DEPLOY.md#several-models-on-one-fpga).

## How images are handled

- **Template.**  `idefics3.py` renders SmolVLM's chat template with the
  image blocks.
- **Pixels.**  `vlm_image.py` turns a data URL into 512 × 512 pixels with
  Pillow's LANCZOS, the same pixels as the numeric study's.
- **Encoding.**  Before each new image block the backend calls the
  library's `llm_image()`, which runs the vision encoder and keeps the
  image features in the library.  In the prompt, the image's positions use
  token ids past the end of the vocabulary (vocab + k for the k-th row).
  The text model reads the k-th row of image features for them, instead
  of a word embedding.
- **The prefix cache** is keyed by the image content, so a follow-up
  question about the same image skips the vision encoder.
