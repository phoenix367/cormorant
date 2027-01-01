# Build Targets

Reference for every `make` target produced by the top-level CMake project.

## Setup

The project requires an **out-of-source** build (an in-source `cmake` aborts
with a `FATAL_ERROR`):

```bash
mkdir build && cd build
cmake ..
```

Each kernel also configures on its own, with the same target names
(`cmake -S kernels/<k> -B <dir>` for `matmul_rtl`, `vectorop_rtl`,
`pool_rtl`, `conv_rtl` — each with its C++ reference model, `model/` —, `rowops_rtl`, and
`cmake -S kernels/<k>_rtl/model -B <dir>` for a model alone): `cmake/AxiPlatform.cmake`, which the top level includes too,
sets `AXI_BUS_WIDTH`, `AXI_PLATFORM` and the platform list.

Key configure-time cache variables:

| Variable | Default | Effect |
|----------|---------|--------|
| `AXI_BUS_WIDTH` | 32 | Informational since the last HLS synthesis (ConvKernel's) was retired: it was the `-m_axi_max_widen_bitwidth` cap (32/64/128/256/512) of HLS auto-widening.  Every kernel IP is SystemVerilog with fixed 128-bit data ports, so it affects no IP — only the ConvKernel C++ model's `kAxiBusWidth` |
| `AXI_PLATFORM` | `kv260` | Platform whose `platforms/<name>.json` bounds drive the C-sim `Config.h` |
| `VA_DATA_TYPE`, `CONV_DATA_TYPE` / `CONV_ACC_DATA_TYPE`, `MM_DATA_TYPE` / `MM_ACC_DATA_TYPE`, `POOL_DATA_TYPE` / `POOL_ACC_DATA_TYPE` | `ap_fixed<16,8>` / `ap_fixed<32,16>` | Element / accumulator types. Tile sizes and bounds are not cache variables — they come from the platform JSON ([PLATFORM_CONFIGURATION.md](PLATFORM_CONFIGURATION.md)) |

IP-packaging / synthesis / hardware targets require **Vivado 2025.2** — source
`<Xilinx>/2025.2/Vitis/settings64.sh` (it puts `vivado` and `xclbinutil` on
`PATH`) before invoking them. The C-simulation targets need only
the Vitis HLS headers (`ap_fixed.h`, `ap_int.h`, `hls_burst_maxi.h`, found
via `$XILINX_HLS` / `$XILINX_VITIS`, which `settings64.sh` sets — configure
says so when they are missing):
every kernel header includes them unconditionally, so the CMake `float`
fallback taken when they are missing no longer compiles.

---

## Kernel libraries

Static libraries — intermediate build products, linked by the test
targets. Rarely built directly.

| Target | Description |
|--------|-------------|
| `vectorop_model` | VectorOPKernel's C++ reference model (`kernels/vectorop_rtl/model`; it began as the retired HLS kernel) |
| `conv_model` | ConvKernel's C++ reference model (`kernels/conv_rtl/model`; it began as the retired HLS kernel) — configured type (`ap_fixed<16,8>` by default) |
| `matmul_model` | MatmulKernel's C++ reference model (`kernels/matmul_rtl/model`; it began as the retired HLS kernel) — configured type (`ap_fixed<16,8>` by default) |
| `pool_model` / `pool_model_float` | PoolingKernel's C++ reference model (`kernels/pool_rtl/model`; it began as the retired HLS kernel) — configured type / forced-`float` builds |

`pool_model_float` forces `Data_t=float` regardless of HLS availability;
no test target links it.  ConvKernel and MatmulKernel have no float
variant: their 128-bit ports pack 16-bit elements, so the kernels only
build with a 16-bit `Data_t` (`TestMatmulModelBlas` drives the configured
`matmul_model`).

---

## C-simulation tests

Compile and run with GCC against the Vitis HLS headers — no Vitis tools,
no hardware.

| Target | Kernel | Description |
|--------|--------|-------------|
| `TestVectorOpModel` | VectorOPKernel (C++ model) | All 10 element-wise ops across sizes + saturation cases + every Q8.8 input of each activation + both softmax modes + broadcast / stride-0 / `act` geometry cases |
| `TestConvModel` | ConvKernel (C++ model) | Model vs naive reference oracle; also registered as the CTest test `TestConvModelSweep` (`TestConvModel --sweep 300`, randomised geometries, ~1 min) |
| `TestConvModelGrid` | ConvKernel (C++ model) | MAC-grid unit test on `include/ConvMacGrid.h` alone |
| `TestMatmulModel` | MatmulKernel (C++ model) | Model vs the `ref_matmul_2d` / `ref_matmul_batch` oracle, all shape cases; `--dump-data` writes the RTL fixtures |
| `TestMatmulModelBlas` | MatmulKernel (C++ model) | configured model vs `cblas_sgemm`, bit-exact on 2^-8-grid inputs — only if BLAS is found |
| `TestPoolModel` | PoolingKernel (C++ model) | Max/Average/Lp pooling + global variants; `--dump-data` writes the RTL fixtures |
| `TestMatmulRtl` | MatmulKernel (RTL) | Verilator testbench of the SystemVerilog kernel; the CTest test runs the 50 checked-in fixtures + 200 random cases (~50 s) — only if Verilator 5.x is found ([below](#rtl-matmulkernel-systemverilog)) |
| `TestVectorOpRtl` | VectorOPKernel (RTL) | Verilator testbench of the SystemVerilog kernel; CTest runs it on the 212 checked-in fixtures, 300 random jobs, 8 every-input activation jobs and 2 every-input softmax jobs checked against the C++ model — only if Verilator 5.x is found ([below](#rtl-vectoropkernel-systemverilog)) |
| `TestPoolRtl` | PoolingKernel (RTL) | Verilator testbench of the SystemVerilog kernel; CTest runs it on the 45 checked-in fixtures and 200 random jobs checked against the C++ model — only if Verilator 5.x is found ([below](#rtl-poolingkernel-systemverilog)) |
| `TestConvRtl` | ConvKernel (RTL) | Verilator testbench of the SystemVerilog kernel; CTest runs it on the 66 checked-in fixtures and 200 random jobs checked against the C++ model — only if Verilator 5.x is found ([below](#rtl-convkernel-systemverilog)) |
| `TestRowOpsRtl` | RowOpsKernel (RTL) | Verilator testbench of the SystemVerilog kernel; CTest runs it on the 43 checked-in RowOps fixtures, the descriptor-chain fixtures and random jobs and chains checked against its C++ oracle — only if Verilator 5.x is found ([below](#rtl-rowopskernel-systemverilog)) |
| `TestMatmulI8Rtl` | MatmulKernel8 (RTL, 8-bit) | Verilator testbench of the 8-bit configuration's MatmulKernel; CTest runs it on the 24 fixtures of `int8_spec` and 200 random cases checked against its C++ oracle — only if Verilator 5.x is found ([below](#rtl-matmulkernel8-systemverilog-8-bit)) |
| `TestConvI8Rtl` | ConvKernel8 (RTL, 8-bit) | Verilator testbench of the 8-bit configuration's ConvKernel; CTest runs it on the 86 fixtures of `int8_spec` and 200 random jobs checked against its C++ oracle — only if Verilator 5.x is found ([below](#rtl-convkernel8-systemverilog-8-bit)) |
| `TestVectorOpI8Rtl` | VectorOPKernel8 (RTL, 8-bit) | Verilator testbench of the 8-bit configuration's VectorOPKernel; CTest runs the Q8.8 fixtures and cases (but DIV, which VectorOPKernel8 leaves out) against the C++ model and the 30 int8 fixtures of `int8_spec` against its int8 oracle, with 300 random jobs — only if Verilator 5.x is found ([below](#rtl-vectoropkernel8-systemverilog-8-bit)) |
| `TestBcuSeqRtl` | BCU-1525 command sequencer (RTL) | Verilator testbench of `hw/bcu1525/rtl/bcu_seq*.sv` against kernel stubs, built for both kernel sets; CTest runs `TestBcuSeqRtl` (all five lanes) and `TestBcuSeqRtl_i8` (no lane 1) on 1000 random programs each (`BCU_SEQ_RANDOM_PROGRAMS`) with the host's traffic beside them, then the directed tests (~7 s each) — only if Verilator 5.x is found ([BCU1525_SEQ_PLAN](../plans/BCU1525_SEQ_PLAN.md) §8.1) |

| Aggregate | Description |
|-----------|-------------|
| `run_tests` | Builds `TestVectorOpModel`, `TestConvModel`, `TestConvModelGrid`, `TestMatmulModel`, `TestPoolModel` (and `TestMatmulModelBlas`, `TestMatmulRtl`, `TestVectorOpRtl`, `TestPoolRtl`, `TestConvRtl`, `TestRowOpsRtl`, `TestMatmulI8Rtl`, `TestConvI8Rtl`, `TestVectorOpI8Rtl`, `TestRowOpsI8Rtl`, `TestPoolI8Rtl`, `conv_rtl_dsp_check`, `conv_i8_rtl_dsp_check`, `TestBcuSeqRtl` when present), then runs `ctest --output-on-failure` |
| `test` | Runs the CTest tests without rebuilding (equivalent to `ctest`) |

CTest registers forty tests: `TestVectorOpModel`, `TestConvModel`,
`TestConvModelGrid`, `TestConvModelSweep`, `TestMatmulModel`, `TestMatmulModelBlas` (only
with BLAS), `TestPoolModel`, `MatmulRtlDriver`, `TestMatmulRtl` (only
with Verilator), `VectorOpRtlDriver`, `VectorOpRtlActRom` and
`VectorOpRtlSmxRom` (the generated activation and exponential tables are
current), `TestVectorOpRtl` (only with Verilator), `PoolRtlDriver`,
`TestPoolRtl` (only with Verilator), `ConvRtlDriver`, `TestConvRtl` (only
with Verilator), `ConvRtlDsp` (only with Verilator and Vivado's
`DSP48E2.v` unisim model), `RowOpsRtlDriver`, `TestRowOpsRtl` (only with
Verilator), `MatmulI8RtlDriver`, `MatmulI8RtlFixtures` (only with numpy),
`TestMatmulI8Rtl` (only with Verilator), `ConvI8RtlDriver`, `ConvI8RtlFixtures` (only
with numpy), `TestConvI8Rtl`, `TestConvI8RtlWide` (only with Verilator), `ConvI8RtlDsp` (only with
Verilator and Vivado's `DSP48E2.v`), `VectorOpI8RtlDriver`, `VectorOpI8RtlActRom`,
`VectorOpI8RtlSmxRom`, `VectorOpI8RtlFixtures` (only with numpy), `TestVectorOpI8Rtl`
(only with Verilator), `RowOpsI8RtlDriver`, `RowOpsI8RtlFixtures` (only with numpy),
`TestRowOpsI8Rtl` (only with Verilator),
`PoolI8RtlDriver`, `PoolI8RtlFixtures` (only with numpy), `TestPoolI8Rtl` (only with
Verilator and the Vitis HLS headers), `TestBcuSeqRtl` and `TestBcuSeqRtl_i8` (only with
Verilator).

---

## IP export

Every kernel of the hardware build is SystemVerilog, packaged as a Vivado
IP under `build/rtl_ip/<Name>_ip` (the targets in the five RTL sections
below; Vivado only).

| Target | Description |
|--------|-------------|
| `synthesize_kv260` | Aggregate — the five kernel IPs: `package_vectorop_rtl`, `package_conv_rtl`, `package_matmul_rtl`, `package_pool_rtl` and `package_rowops_rtl` (the row-ops unit) |

A `synthesize_<platform>` aggregate is generated for every
`platforms/<platform>.json` file; the IPs are packaged for the part of the
`AXI_PLATFORM` platform, whose bounds the RTL kernels hold as constants.

No kernel has a Vitis HLS synthesis or C/RTL co-simulation target any more:
ConvKernel's was the last (CONV_RTL_PLAN phase 3; MatmulKernel's went in
MATMUL_RTL_PLAN phase 4, VectorOPKernel's in VECTOROP_RTL_PLAN phase 3,
PoolingKernel's in POOL_RTL_PLAN phase 3).  The HLS kernels' C++ lives on
as the C++ reference models and fixture generators in `model/` of each RTL
kernel — `kernels/conv_rtl/model` (`TestConvModel`, `TestConvModelSweep`,
`gen_conv_test_data`), `kernels/matmul_rtl/model` (`TestMatmulModel`,
`TestMatmulModelBlas`, `gen_matmul_test_data`), `kernels/vectorop_rtl/model`
(`TestVectorOpModel`, `gen_vectorop_test_data`) and `kernels/pool_rtl/model`
(`TestPoolModel`, `gen_pool_test_data`), without the HLS pragmas; the RTL
kernels are simulated with Verilator and xsim.

---

## RTL MatmulKernel (SystemVerilog)

The MatmulKernel of the hardware build, `kernels/matmul_rtl/`
([MATMUL_RTL_KERNEL](../kernels/MATMUL_RTL_KERNEL.md)): a drop-in for the
retired HLS kernel (same VLNV, registers, layouts and bits).  Each target exists
only when its tool is found: Verilator 5.x (`sudo apt install verilator`) for
the testbench and lint, Vivado for the rest (`driver_matmul_rtl` needs only
Python).

| Target | Description |
|--------|-------------|
| `TestMatmulRtl` | Verilator testbench `build/kernels/matmul_rtl/vl/Vtb` (in `all`); CTest runs it on the fixtures + random cases |
| `lint_matmul_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_matmul_rtl` | Cycle counts / MAC per cycle of typical shapes (ideal memory) |
| `matmul_rtl_tb_fst` / `matmul_rtl_tb_vcd` | The testbench with FST / VCD tracing (`vlt/Vtb`, `vcd/Vtb`; `--case "..." --trace FILE`) |
| `driver_matmul_rtl` | The C driver (`scripts/gen_driver.py`, the HLS driver's API) → `build/kernels/matmul_rtl/driver/MatmulKernel_v1_0/`, compiled with `-Werror`; CTest `MatmulRtlDriver` checks its register table against the RTL |
| `package_matmul_rtl` | Vivado IP `xilinx.com:hls:MatmulKernel:1.0` with the driver → `build/rtl_ip/MatmulKernel_ip` (+ `.zip`), ~20 s |
| `synth_matmul_rtl` | Vivado out-of-context synthesis + P&R on the platform's part at `MM_RTL_PERIOD` ns (default 3.333) → `build/kernels/matmul_rtl/synth/*.rpt` |
| `xsim_matmul_rtl` | `xvlog` / `xelab` parse and elaboration |
| `neteq_matmul_rtl` | Vivado's OOC-synthesised netlist of the IP against the RTL, in lockstep in xsim on board-like jobs (`tools/neteq`; exit 1 on a mismatch) → `build/kernels/matmul_rtl/neteq/` |
| `sysim_matmul_rtl` | The test stand's MatmulKernel block design (PS VIP, interconnect, DDR model, `matmul_tb.sv`) with this IP, gmem2 upgraded to 128, on a copy in `build/kernels/matmul_rtl/sysim/` (~4 min) |

The IP is packaged outside `build/kernels/`, in `build/rtl_ip/`.  The
hardware targets scan `build/ip_repo_kv260/` (target `ip_repo_kv260`: links
the five RTL IPs), and `behavior_test_matmul` takes the
RTL IP (depending on `package_matmul_rtl`).  After the IP upgrade, both the
`cormorant_hw_128` scripts and the test stand put every kernel instance's
`C_M_AXI_*_DATA_WIDTH` back to its IP's default, so `MatmulKernel_0`'s gmem2
becomes 128 (the test stand's block design still says 32, the HLS kernel's width).
Projects take the driver from `driver_matmul_rtl`'s output
(`build/kernels/matmul_rtl/driver/MatmulKernel_v1_0/src`; the packaged IP
carries the same files).

---

## RTL VectorOPKernel (SystemVerilog)

The VectorOPKernel of the hardware build, `kernels/vectorop_rtl/`
([VECTOROP_RTL_KERNEL](../kernels/VECTOROP_RTL_KERNEL.md)): a drop-in for the
retired HLS kernel (same VLNV, registers, m_axi bus parameters and bits).
Each target exists only when its tool is found, as for MatmulKernel
(`driver_vectorop_rtl` needs only Python).

| Target | Description |
|--------|-------------|
| `TestVectorOpRtl` | Verilator testbench `build/kernels/vectorop_rtl/vl/Vtb` (in `all`); CTest runs it on the fixtures + random jobs (`VO_RTL_RANDOM_CASES`, checked against the C++ model when the Vitis HLS headers are found) |
| `lint_vectorop_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_vectorop_rtl` | Cycle counts of typical jobs (ideal memory) |
| `vectorop_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`; `--case "..." --trace FILE`) |
| `driver_vectorop_rtl` | The C driver (`scripts/gen_driver.py`, the HLS driver's API and files) → `build/kernels/vectorop_rtl/driver/VectorOPKernel_v1_0/`, compiled with `-Werror`; CTest `VectorOpRtlDriver` checks its register table against the RTL |
| `package_vectorop_rtl` | Vivado IP `xilinx.com:hls:VectorOPKernel:1.0` with the driver → `build/rtl_ip/VectorOPKernel_ip` (+ `.zip`) |
| `synth_vectorop_rtl` | Vivado out-of-context synthesis + P&R on the platform's part at `VO_RTL_PERIOD` ns (default 3.333) → `build/kernels/vectorop_rtl/synth/*.rpt` |
| `xsim_vectorop_rtl` | `xvlog` / `xelab` parse and elaboration |
| `neteq_vectorop_rtl` | Vivado's OOC-synthesised netlist of the IP against the RTL, in lockstep in xsim on board-like jobs (`tools/neteq`; exit 1 on a mismatch) → `build/kernels/vectorop_rtl/neteq/` |
| `sysim_vectorop_rtl` | The test stand's VectorOPKernel block design (PS VIP, interconnect, DDR model) with this IP, on a copy in `build/kernels/vectorop_rtl/sysim/` |

As for MatmulKernel, the IP is packaged in `build/rtl_ip/`, `ip_repo_kv260`
links it and `behavior_test_vectorop` takes it (depending on
`package_vectorop_rtl`).  Its m_axi interfaces declare the HLS export's bus
parameters (16 outstanding bursts, 64-beat reads, 256-beat writes, gmem0/1
read-only, gmem2 write-only), so the block design sizes the crossbar slots as
for the HLS kernel.  Projects take the driver from `driver_vectorop_rtl`'s
output (`build/kernels/vectorop_rtl/driver/VectorOPKernel_v1_0/src`; the
packaged IP carries the same files).

---

## RTL PoolingKernel (SystemVerilog)

The PoolingKernel of the hardware build, `kernels/pool_rtl/`
([POOL_RTL_KERNEL](../kernels/POOL_RTL_KERNEL.md)): a drop-in for the
retired HLS kernel (same VLNV, ports, registers, m_axi bus parameters and bits).
Each target exists only when its tool is found, as for MatmulKernel
(`driver_pool_rtl` needs only Python).

| Target | Description |
|--------|-------------|
| `TestPoolRtl` | Verilator testbench `build/kernels/pool_rtl/vl/Vtb` (in `all`); CTest runs it on the fixtures + random jobs (`PL_RTL_RANDOM_CASES`, checked against the C++ model when the Vitis HLS headers are found) |
| `lint_pool_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_pool_rtl` | Cycle counts of typical jobs (ideal memory) |
| `pool_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`; `--case "..." --trace FILE`) |
| `driver_pool_rtl` | The C driver (`scripts/gen_driver.py`, the HLS driver's API and files) → `build/kernels/pool_rtl/driver/PoolingKernel_v1_0/`, compiled with `-Werror`; CTest `PoolRtlDriver` checks its register table against the RTL |
| `package_pool_rtl` | Vivado IP `xilinx.com:hls:PoolingKernel:1.0` with the driver → `build/rtl_ip/PoolingKernel_ip` (+ `.zip`) |
| `synth_pool_rtl` | Vivado out-of-context synthesis + P&R on the platform's part at `PL_RTL_PERIOD` ns (default 3.333) → `build/kernels/pool_rtl/synth/*.rpt` |
| `xsim_pool_rtl` | `xvlog` / `xelab` parse and elaboration |
| `neteq_pool_rtl` | Vivado's OOC-synthesised netlist of the IP against the RTL, in lockstep in xsim on board-like jobs (`tools/neteq`; exit 1 on a mismatch) → `build/kernels/pool_rtl/neteq/` |
| `sysim_pool_rtl` | The test stand's PoolingKernel block design (PS VIP, interconnect, DDR model) with this IP, on a copy in `build/kernels/pool_rtl/sysim/` |

As for the other RTL kernels, the IP is packaged in `build/rtl_ip/`,
`ip_repo_kv260` links it and `behavior_test_pool` takes it (depending on
`package_pool_rtl`).  Its m_axi interfaces declare the HLS export's bus
parameters (16-beat bursts; gmem0 read-only with 16 outstanding bursts, gmem1
write-only with 8), so the block design sizes the crossbar slots as for the
HLS kernel.  `kernels/pool_rtl/rtl/pl_pkg.sv`
holds the platform's `kernels.pool` bounds as constants: configure stops
with a `FATAL_ERROR` when they differ from the platform JSON.  Projects take
the driver from `driver_pool_rtl`'s output
(`build/kernels/pool_rtl/driver/PoolingKernel_v1_0/src`; the packaged IP
carries the same files).

---

## RTL ConvKernel (SystemVerilog)

The ConvKernel of the hardware build, `kernels/conv_rtl/`
([CONV_RTL_KERNEL](../kernels/CONV_RTL_KERNEL.md)): a drop-in for the
retired HLS kernel (same VLNV `xilinx.com:hls:ConvKernel:1.0`, ports,
registers, m_axi bus parameters, DDR layouts and bits).  Each target exists
only when its tool is found, as for the other RTL kernels (`driver_conv_rtl`
needs only Python).

| Target | Description |
|--------|-------------|
| `TestConvRtl` | Verilator testbench `build/kernels/conv_rtl/vl/Vtb` (in `all`); CTest runs it on the fixtures + random jobs (`CV_RTL_RANDOM_CASES`, checked against the C++ model when the Vitis HLS headers are found); `--case "…"`, `--only I,J`, `--no-oracle` for one job |
| `conv_rtl_dsp_check` | `cv_mac_chain`'s behavioural model (what the testbench simulates) against Vivado's DSP48E2 unisim model (what the hardware is), every cycle on random stimulus → `dsp/Vdsp`, CTest `ConvRtlDsp` |
| `lint_conv_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_conv_rtl` | Cycle counts of the board benchmarks' layers (ideal memory) |
| `conv_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`; `--case "..." --trace FILE`; the conv-rtl-trace skill) |
| `driver_conv_rtl` | The C driver (`scripts/gen_driver.py`, the HLS driver's API and files) → `build/kernels/conv_rtl/driver/ConvKernel_v1_0/`, compiled with `-Werror`; CTest `ConvRtlDriver` checks its register table against the RTL |
| `package_conv_rtl` | Vivado IP `xilinx.com:hls:ConvKernel:1.0` with the driver → `build/rtl_ip/ConvKernel_ip` (+ `.zip`) |
| `synth_conv_rtl` | Vivado out-of-context synthesis + P&R on the platform's part at `CV_RTL_PERIOD` ns (default 3.333) → `build/kernels/conv_rtl/synth/*.rpt` |
| `xsim_conv_rtl` | `xvlog` / `xelab` parse and elaboration |
| `sysim_conv_rtl` | The test stand's ConvKernel block design (PS VIP, interconnect, DDR model, the DSP48E2 models) with this IP, on a copy in `build/kernels/conv_rtl/sysim/` (~75 min; measured 2026-10-05, with the 63 fixtures of then) |

As for the other RTL kernels, the IP is packaged in `build/rtl_ip/`,
`ip_repo_kv260` links it and `behavior_test_conv` takes it (depending on
`package_conv_rtl`).  Its m_axi interfaces declare the HLS export's bus
parameters, so the block design sizes the crossbar slots as for the HLS
kernel.  `kernels/conv_rtl/rtl/cv_pkg.sv` holds the platform's
`kernels.conv` bounds as constants: configure stops with a `FATAL_ERROR`
when they differ from the platform JSON.  Projects take the driver from
`driver_conv_rtl`'s output (`build/kernels/conv_rtl/driver/ConvKernel_v1_0/src`;
the packaged IP carries the same files).

---

## RTL RowOpsKernel (SystemVerilog)

The row-ops unit of HOSTOPS_PLAN, `kernels/rowops_rtl/`
([ROWOPS_RTL_KERNEL](../kernels/ROWOPS_RTL_KERNEL.md)): the host float row
ops (residual adds, RMSNorm / LayerNorm, SiLU · up, dequantisation, RoPE,
transposes and copies, Piper's FOLD and GATE) in fixed point on one read+write m_axi port — in
the hardware build since bitstream `1cedaf2ed816` (phase 3; the scheduler lane is phase 2).
Each target exists only when its tool is found, as for the other RTL
kernels; the fixtures come from the Python specification
(`inference-scheduler/src/rowops_spec.py`), not from a C-simulation target.

| Target | Description |
|--------|-------------|
| `TestRowOpsRtl` | Verilator testbench `build/kernels/rowops_rtl/vl/Vtb` (in `all`); CTest runs the 43 checked-in RowOps fixtures (`hw/test_data/rowops_test_data/`) + random jobs (`RO_RTL_RANDOM_CASES`, default 300) and the `chains/` fixtures + random descriptor chains (`RO_RTL_CHAIN_CASES`, default 300) against the C++ oracle `tb/verilator/rowops_ref.h` under randomised AXI timing |
| `lint_rowops_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_rowops_rtl` | Cycle counts of the shipped models' job shapes (ideal memory) |
| `rowops_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`; `--case "op n c1 c2 [mode]" --trace FILE`) |
| `driver_rowops_rtl` | The C driver (`scripts/gen_driver.py`, the HLS drivers' API) → `build/kernels/rowops_rtl/driver/RowOpsKernel_v1_0/`, compiled with `-Werror`; CTest `RowOpsRtlDriver` checks its register table against `rtl/ro_ctrl_s_axi.sv` |
| `package_rowops_rtl` | Vivado IP `xilinx.com:hls:RowOpsKernel:1.0` with the driver → `build/rtl_ip/RowOpsKernel_ip` (+ `.zip`) |
| `synth_rowops_rtl` | Vivado out-of-context synthesis + P&R on the platform's part at `RO_RTL_PERIOD` ns (default 3.333) → `build/kernels/rowops_rtl/synth/*.rpt` |
| `xsim_rowops_rtl` | `xvlog` / `xelab` parse and elaboration |

The fixtures (and `tables.hex`, the 64 KiB table image the kernel's TLOAD
op reads once after the bitstream) are regenerated by hand
(`inference-scheduler/.venv/bin/python
kernels/rowops_rtl/scripts/gen_fixtures.py --out hw/test_data/rowops_test_data`;
`--check` compares) when the specification or a case changes.

## RTL MatmulKernel8 (SystemVerilog, 8-bit)

The MatmulKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10),
`kernels/matmul_i8_rtl/` ([MATMUL_I8_RTL_KERNEL](../kernels/MATMUL_I8_RTL_KERNEL.md)):
int8 weights, int8 (static or blocked) or int16 activations, per-column bias and
shift, int8 or int16 C, bit-exact with `inference-scheduler/src/int8_spec.py`.  It is
not part of the int16 hardware build (`synthesize_<platform>`, `build_hw_<platform>`), nor
since INT8_PLAN §11.9 of the 8-bit one: `kv260_i8.json` says `matmul.present: false`, so
`synthesize_kv260_i8` packages the other four 8-bit IPs and the scheduler runs every MatMul
on ConvKernel8.  The kernel and its tests stay in the tree.

| Target | Description |
|--------|-------------|
| `TestMatmulI8Rtl` | Verilator testbench `build/kernels/matmul_i8_rtl/vl/Vtb` (in `all`); CTest runs the 24 checked-in fixtures (`hw/test_data/matmul_i8_test_data/`) + 200 random cases (`M8_RTL_RANDOM_CASES`) against the C++ oracle `tb/verilator/m8_ref.h` under randomised AXI timing, and the oracle against the fixtures |
| `lint_matmul_i8_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_matmul_i8_rtl` | Cycle counts of typical shapes (ideal memory) |
| `matmul_i8_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`; `--case "n k m batch packed kw fmt" --trace FILE`) |
| `driver_matmul_i8_rtl` | The C driver (`scripts/gen_driver.py`: MatmulKernel's generator with this register table) → `build/kernels/matmul_i8_rtl/driver/MatmulKernel8_v1_0/`, compiled with `-Werror`; CTest `MatmulI8RtlDriver` checks the table against `rtl/m8_ctrl_s_axi.sv` |
| `package_matmul_i8_rtl` | Vivado IP `xilinx.com:hls:MatmulKernel8:1.0` with the driver → `build/rtl_ip/MatmulKernel8_ip` (+ `.zip`) |
| `synth_matmul_i8_rtl` | Vivado out-of-context synthesis + P&R on the platform's part at `M8_RTL_PERIOD` ns (default 3.333) → `build/kernels/matmul_i8_rtl/synth/*.rpt` |
| `xsim_matmul_i8_rtl` | `xvlog` / `xelab` parse and elaboration |

The fixtures are regenerated by hand (`python3 kernels/matmul_i8_rtl/scripts/gen_fixtures.py`)
when the specification or a case changes; CTest `MatmulI8RtlFixtures` runs it with
`--check`.

## RTL ConvKernel8 (SystemVerilog, 8-bit)

The ConvKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.3),
`kernels/conv_i8_rtl/` ([CONV_I8_RTL_KERNEL](../kernels/CONV_I8_RTL_KERNEL.md)).
- The datapath: the int16 kernel's 512 MAC/cycle grid with int8 weights, int8 (static or
  blocked) or int16 x widened as it loads, per-channel bias and shift, and int8 or int16
  y.
- The reference: bit-exact with `inference-scheduler/src/int8_spec.py`.
- Not part of the int16 hardware build.

| Target | Description |
|--------|-------------|
| `TestConvI8Rtl` | Verilator testbench `build/kernels/conv_i8_rtl/vl/Vtb` (in `all`); CTest runs the 86 checked-in fixtures (`hw/test_data/conv_i8_test_data/`) + 200 random jobs (`C8_RTL_RANDOM_CASES`) against the C++ oracle `tb/verilator/cv8_ref.h` under randomised AXI timing, and the oracle against the fixtures |
| `TestConvI8RtlWide` | The same testbench of the wide configuration (`build/kernels/conv_i8_rtl/vlw/Vtb`, in `all`; `C8_RTL_WIDE`, default `-GXB=64 -GNPIX=4 -GPBANK=1 -GCBAL=1`, the BCU-1525's: [CONV8_WIDE_PLAN](../plans/CONV8_WIDE_PLAN.md)); CTest runs it on the same jobs |
| `conv_i8_rtl_dsp_check` | `cv8_mac_chain`'s behavioural model against Vivado's DSP48E2 model (CTest `ConvI8RtlDsp`) |
| `lint_conv_i8_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_conv_i8_rtl` | Cycle counts of the ConvKernel benchmarks (ideal memory) |
| `conv_i8_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`) |
| `driver_conv_i8_rtl` | The C driver (`scripts/gen_driver.py`) → `build/kernels/conv_i8_rtl/driver/ConvKernel8_v1_0/`, compiled with `-Werror`; CTest `ConvI8RtlDriver` checks the table against `rtl/cv8_ctrl_s_axi.sv` |
| `package_conv_i8_rtl` | Vivado IP `xilinx.com:hls:ConvKernel8:1.0` with the driver → `build/rtl_ip/ConvKernel8_ip` (+ `.zip`) |
| `synth_conv_i8_rtl` | Vivado out-of-context synthesis + P&R at `C8_RTL_PERIOD` ns (default 3.333) → `build/kernels/conv_i8_rtl/synth/*.rpt` |
| `xsim_conv_i8_rtl` | `xvlog` / `xelab` parse and elaboration |

The fixtures are regenerated by hand (`python3 kernels/conv_i8_rtl/scripts/gen_fixtures.py`);
CTest `ConvI8RtlFixtures` runs it with `--check`.

## RTL VectorOPKernel8 (SystemVerilog, 8-bit)

The VectorOPKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.4),
`kernels/vectorop_i8_rtl/` ([VECTOROP_I8_RTL_KERNEL](../kernels/VECTOROP_I8_RTL_KERNEL.md)).
- A copy of the RTL VectorOPKernel with every Q8.8 mode (its oracle: the C++ model in
  `kernels/vectorop_rtl/model`; no DIV) and an int8 mode: 8 lanes, static or offset operands
  pre-shifted onto a common grid, ADD / SUB / MUL or a alone, a clamp, rne, saturation.
- The reference for the int8 mode: bit-exact with `inference-scheduler/src/int8_spec.py`.
- Not part of the int16 hardware build.

| Target | Description |
|--------|-------------|
| `TestVectorOpI8Rtl` | Verilator testbench `build/kernels/vectorop_i8_rtl/vl/Vtb` (in `all`); CTest runs the Q8.8 fixtures (`hw/test_data/vecop_test_data/`, but those with DIV) and the RTL VectorOPKernel's exhaustive activation / softmax cases against the C++ model, the 30 int8 fixtures (`hw/test_data/vecop_i8_test_data/`) against the oracle `tb/verilator/vo8_ref.h` (and the oracle against them), and 300 random jobs (`V8_RTL_RANDOM_CASES`, a third int8) under randomised AXI timing |
| `lint_vectorop_i8_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_vectorop_i8_rtl` | Cycle counts of the benchmarks (ideal memory; `perf8_*` the int8 ones) |
| `vectorop_i8_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`) |
| `driver_vectorop_i8_rtl` | The C driver (`scripts/gen_driver.py`) → `build/kernels/vectorop_i8_rtl/driver/VectorOPKernel8_v1_0/`, compiled with `-Werror`; CTest `VectorOpI8RtlDriver` checks the table against `rtl/vo8_ctrl_s_axi.sv` |
| `package_vectorop_i8_rtl` | Vivado IP `xilinx.com:hls:VectorOPKernel8:1.0` with the driver → `build/rtl_ip/VectorOPKernel8_ip` (+ `.zip`) |
| `synth_vectorop_i8_rtl` | Vivado out-of-context synthesis + P&R at `V8_RTL_PERIOD` ns (default 3.333) → `build/kernels/vectorop_i8_rtl/synth/*.rpt` |
| `xsim_vectorop_i8_rtl` | `xvlog` / `xelab` parse and elaboration |

The int8 fixtures are regenerated by hand (`python3 kernels/vectorop_i8_rtl/scripts/gen_fixtures.py`);
CTest `VectorOpI8RtlFixtures` runs it with `--check`, and `VectorOpI8RtlActRom` /
`VectorOpI8RtlSmxRom` check the copied tables against the RTL VectorOPKernel's generators.

## RTL RowOpsKernel8 (SystemVerilog, 8-bit)

The row-ops unit of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.7),
`kernels/rowops_i8_rtl/` ([ROWOPS_I8_RTL_KERNEL](../kernels/ROWOPS_I8_RTL_KERNEL.md)).
- A copy of the RTL RowOpsKernel (modules `ro8_*`, top `RowOpsKernel8`), bit-exact with
  `inference-scheduler/src/rowops_spec.py`; TRANSPOSE's tile buffer in block RAM; the int8
  C kind `K_I8` (INT8_PLAN §10.10).
- Not part of the int16 hardware build.

| Target | Description |
|--------|-------------|
| `TestRowOpsI8Rtl` | Verilator testbench `build/kernels/rowops_i8_rtl/vl/Vtb` (in `all`); CTest runs the RTL RowOpsKernel's fixtures (`hw/test_data/rowops_test_data/`, the chain fixtures among them), the int8 fixtures (`hw/test_data/rowops_i8_test_data/`), 300 random cases and 300 random descriptor chains against the C++ oracle `tb/verilator/rowops_ref.h` |
| `lint_rowops_i8_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_rowops_i8_rtl` | Cycle counts of the shipped models' job shapes (ideal memory) |
| `rowops_i8_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`) |
| `driver_rowops_i8_rtl` | The C driver (`scripts/gen_driver.py`) → `build/kernels/rowops_i8_rtl/driver/RowOpsKernel8_v1_0/`, compiled with `-Werror`; CTest `RowOpsI8RtlDriver` checks the table against `rtl/ro8_ctrl_s_axi.sv` |
| `package_rowops_i8_rtl` | Vivado IP `xilinx.com:hls:RowOpsKernel8:1.0` with the driver → `build/rtl_ip/RowOpsKernel8_ip` (+ `.zip`) |
| `synth_rowops_i8_rtl` | Vivado out-of-context synthesis + P&R at `R8_RTL_PERIOD` ns (default 3.333) → `build/kernels/rowops_i8_rtl/synth/*.rpt` |
| `xsim_rowops_i8_rtl` | `xvlog` / `xelab` parse and elaboration |

The int8 fixtures are regenerated by hand (`python3 kernels/rowops_i8_rtl/scripts/gen_fixtures.py`);
CTest `RowOpsI8RtlFixtures` runs it with `--check`.

## RTL PoolingKernel8 (SystemVerilog, 8-bit)

The PoolingKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.8),
`kernels/pool_i8_rtl/` ([POOL_I8_RTL_KERNEL](../kernels/POOL_I8_RTL_KERNEL.md)).
- A copy of the RTL PoolingKernel with MAX and AVG on Q8.8 (its oracle: the C++ model in
  `kernels/pool_rtl/model`; no Lp) and an int8 mode: MaxPool and the exact average on
  static or offset int8 tensors.
- The reference for the int8 mode: bit-exact with `inference-scheduler/src/int8_spec.py`.
- Not part of the int16 hardware build.

| Target | Description |
|--------|-------------|
| `TestPoolI8Rtl` | Verilator testbench `build/kernels/pool_i8_rtl/vl/Vtb` (in `all`); CTest runs the RTL PoolingKernel's fixtures (`hw/test_data/pool_test_data/`, but Lp's) against the C++ model, the 35 int8 fixtures (`hw/test_data/pool_i8_test_data/`) against the oracle `tb/verilator/pl8_ref.h` (and the oracle against them), and 200 random jobs (`P8_RTL_RANDOM_CASES`, half int8) under randomised AXI timing |
| `lint_pool_i8_rtl` | `verilator --lint-only -Wall` with `scripts/lint_waivers.vlt` |
| `perf_pool_i8_rtl` | Cycle counts of the benchmarks (ideal memory; each shape also in the int8 mode) |
| `pool_i8_rtl_tb_fst` | The testbench with FST tracing (`vlt/Vtb`) |
| `driver_pool_i8_rtl` | The C driver (`scripts/gen_driver.py`) → `build/kernels/pool_i8_rtl/driver/PoolingKernel8_v1_0/`, compiled with `-Werror`; CTest `PoolI8RtlDriver` checks the table against `rtl/pl8_ctrl_s_axi.sv` |
| `package_pool_i8_rtl` | Vivado IP `xilinx.com:hls:PoolingKernel8:1.0` with the driver → `build/rtl_ip/PoolingKernel8_ip` (+ `.zip`) |
| `synth_pool_i8_rtl` | Vivado out-of-context synthesis + P&R at `P8_RTL_PERIOD` ns (default 3.333) → `build/kernels/pool_i8_rtl/synth/*.rpt` |
| `xsim_pool_i8_rtl` | `xvlog` / `xelab` parse and elaboration |

The int8 fixtures are regenerated by hand (`python3 kernels/pool_i8_rtl/scripts/gen_fixtures.py`);
CTest `PoolI8RtlFixtures` runs it with `--check`.

---

## HDL test fixtures

Re-run a C-sim test in `--dump-data` mode to emit hex fixtures
(`manifest.txt` + `test_*.hex`) for the RTL behavior testbenches.

| Target | Description |
|--------|-------------|
| `gen_vectorop_test_data` | VectorOPKernel HDL fixtures |
| `gen_conv_test_data` | ConvKernel HDL fixtures |
| `gen_matmul_test_data` | MatmulKernel HDL fixtures |
| `gen_pool_test_data` | PoolingKernel HDL fixtures |

Output goes to `build/<dir>/` (`vectorop_test_data`, `conv_test_data`,
`matmul_test_data`, `pool_test_data`; override with the `VA_` / `CONV_` /
`MATMUL_` / `POOL_TEST_DATA_DIR` cache variables). The targets exist only
when the Vitis HLS headers are found (VectorOPKernel: only for a 16-bit
`ap_fixed` `VA_DATA_TYPE`). The behaviour tests do **not** read these —
they use the checked-in goldens under `hw/test_data/`
(`vecop_test_data`, `conv_test_data`, `matmul_test_data`,
`pool_test_data`), so regenerated fixtures must be copied there.

---

## RTL behavior tests

Drive the per-kernel `cormorant_test_stand` Vivado project through its xsim
flow with the freshly-built IP catalogue and the checked-in golden fixtures
under `hw/test_data/`. Requires Vivado 2025.2 and the
`hw/cormorant_test_stand` submodule. The scoreboard is written to
`build/kernels/<k>/kv260/<test-stand name>_test_report.json` and
`cmake/check_test_report.py` turns its `summary.all_passed` into the
target's exit code.

| Target | Description |
|--------|-------------|
| `behavior_test_conv` | RTL behavior test — ConvKernel |
| `behavior_test_matmul` | RTL behavior test — MatmulKernel |
| `behavior_test_pool` | RTL behavior test — PoolingKernel |
| `behavior_test_vectorop` | RTL behavior test — VectorOPKernel |
| `behavior_test` | Aggregate — all four kernels in sequence |

`behavior_test_<k>` depends on `package_<k>_rtl` (the IP the test stand's
`.xpr` is pointed at, `build/rtl_ip/<Name>_ip`).  All four
pass (212 VectorOP, 66 Conv, 50 Matmul (11 GEMV), 45 Pool cases).  The runs modify
tracked `.bd` / `.xci` / `.xpr` files of `hw/cormorant_test_stand`; do not
commit them.

---

## Hardware / device tree

Require the `hw/cormorant_hw_128` submodule, Vivado, and `dtc`.

| Target | Description |
|--------|-------------|
| `build_hw_kv260` | Vivado synthesis + implementation + bitstream of the 128-bit block design (`hw/cormorant_hw_128/build.sh all`); depends on `synthesize_kv260`, so it re-packages the five kernel IPs first when their sources changed. Modifies tracked `.bd` / `.xci` / `.xpr` files of the submodule (do not commit them); the `File not found as '…/design_cormorant_wrapper.dcp'; using path …` warning (an old incremental-synthesis checkpoint path in the `.xpr`) is harmless |
| `sim_hw_kv260` | Hardware-level simulation of the integrated design (block-design testbench, 123 cases over the five kernels, ~8 min; see [TESTING.md §3](TESTING.md#3-hardware-simulation-vivado-no-board)); `scripts/sim.tcl` exits 1 unless `simulate.log` contains `ALL TESTS PASSED` |
| `dtbo_kv260_cormorant` | Compile the device-tree blob overlay (`.dtbo`) for the KV260; `dtc`'s `reg_format` / `avoid_default_addr_size` warnings are expected |
| `dtbo_kv260_cormorant_capture` | The same for `dts/kv260/cormorant_capture.dts`, which includes `cormorant.dts` and adds the camera's media pipeline (`build/dts/kv260/design_cormorant_capture.dtbo`; only over a bitstream with the capture path, `demo/camera/README.md`) |

The BCU-1525 card's bitstreams need only Vivado: `hw/bcu1525/scripts/build.tcl` recreates the
whole block design.  The target exists in a build configured for a card platform
(`cmake .. -DAXI_PLATFORM=bcu1525` or `bcu1525_i8`), whose kernel IPs are packaged for its part.
The command sequencer's Verilator targets exist in every build.

| Target | Description |
|--------|-------------|
| `TestBcuSeqRtl` | The command sequencer's Verilator testbench for both kernel sets, `<build>/hw/bcu1525/vl/Vtb` and `vl_i8/Vtb` (in `all`, any platform); CTest `TestBcuSeqRtl` / `TestBcuSeqRtl_i8` ([BCU1525_SEQ_PLAN](../plans/BCU1525_SEQ_PLAN.md) §8.1) |
| `lint_bcu_seq` | `verilator --lint-only -Wall` of `bcu_seq` with `hw/bcu1525/scripts/lint_waivers.vlt`, both lane sets |
| `build_hw_bcu1525` / `build_hw_bcu1525_i8` | Vivado project, block design, synthesis, implementation and bitstream of the card ([BCU1525_PLAN](../plans/BCU1525_PLAN.md) §3.1): the platform's `part` (the 0.72 V variant `xcvu9p-fsgd2104-2LV-e`), the int16 or 8-bit kernels at its `kernel_mhz`, the DDR4 channels of the `BCU1525_CHANNELS` cache variable (empty: all four at 0.72 V).  Depends on `synthesize_<platform>`.  Outputs in `<build>/hw_<platform>/`: `bcu1525_<set>.bit` / `.bin`, `bitstream_id.txt`, `address_map.txt`, the timing and utilisation reports; exits 1 when timing is not met.  `hw/bcu1525/scripts/bcu_card.py load BIT` loads it on the card's host |

---

## CMake built-in targets

| Target | Description |
|--------|-------------|
| `all` | Default — builds libraries and C-sim test executables |
| `clean` | Remove build products |
| `test` | Run CTest |
| `edit_cache` / `rebuild_cache` | Edit / regenerate the CMake cache |
| `depend` | Regenerate dependency information |
