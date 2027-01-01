// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// tb_main.cpp — Verilator testbench of ConvKernel8, the 8-bit ConvKernel
// (kernels/conv_i8_rtl, doc/plans/INT8_PLAN.md §10.3).
//
// Drives the IP top level ConvKernel8 through its AXI4-Lite slave and serves
// gmem0 (x and the δ plane), gmem1 (weight), gmem2 (the parameter records)
// (reads) and gmem3 (y, write) from a sparse byte-addressed DDR model with
// randomised ready / valid timing and read latency.  Checks per job:
//   * every byte of the output region against the C++ oracle (cv8_ref.h:
//     int8_spec's convolution on the same DDR image) — the written elements
//     and the untouched (poisoned) bytes past the tensor alike;
//   * fixtures (scripts/gen_fixtures.py, from inference-scheduler/src/int8_spec.py):
//     the oracle against the specification's y.hex, then the RTL;
//   * that nothing outside the output elements was written, the AXI protocol
//     (bursts never cross 4 KiB, WLAST, at most the declared outstanding
//     bursts), ap_done / interrupt behaviour.
// Jobs outside the contract (a window past the line buffer, kh or kw > 7, a
// padded accumulator row past 65 536 entries; int16 weights with an int16 x,
// depthwise or kh * kw > 32; blocked weights with int16 ones or an int16 x,
// depthwise or kh * kw > 16) and jobs with a zero size must write nothing (the
// model's behaviour there is not defined, so no oracle).
//
// Usage:
//   Vtb [--fixtures DIR] [--random N] [--seed S] [--timing fast|rand|slow]
//       [--case "N IC H W OC OH OW KH KW SH SW DH DW PT PL FMT DW [YCS YCN YGS]"] [--perf]
//       [--case-file F] [--only I,J,...] [--no-oracle] [--quiet] [--max-cycles N]
//       [--trace FILE]
//   --case-file reads one --case geometry per line (17 numbers — the 16th is
//   fmt, b1:0 x (0 int8, 1 int8 blocked, 2 int16), b2 y int16, b3 / b4 y
//   blocked along pixels / channels, b5 conv weights int16, b6 conv weights int8
//   blocked — the y
//   pattern's three optional, then an optional label; '#' comments).  --only
//   runs the listed cases (0-based positions in the list built above).
//   --no-oracle skips the oracle (cycle counts only: the protocol and
//   stray-write checks stay).  CV8_DUMP=1 in the environment prints each job's
//   geometry before it starts and every output element against the oracle.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <fcntl.h>
#include <unistd.h>

#include "VConvKernel8.h"
#include "axi_models.h"
#include "cv8_ref.h"
#if VM_TRACE
#ifdef VCD_TRACE
#include "verilated_vcd_c.h"
using TraceT = VerilatedVcdC;
#else
#include "verilated_fst_c.h"
using TraceT = VerilatedFstC;
#endif
#endif

uint64_t g_cycle = 0;

[[noreturn]] void tb_fatal(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "FATAL @%llu: ", (unsigned long long)g_cycle);
  std::vfprintf(stderr, fmt, ap);
  std::fprintf(stderr, "\n");
  va_end(ap);
  std::exit(2);
}

// Register map (rtl/cv8_ctrl_s_axi.sv; 9-bit addresses)
enum : uint16_t {
  R_CTRL = 0x00, R_GIE = 0x04, R_IER = 0x08, R_ISR = 0x0C,
  R_X = 0x10, R_W = 0x1C, R_B = 0x28, R_Y = 0x34, R_BATCH = 0x40, R_IN_CH = 0x48,
  R_IN_H = 0x50, R_IN_W = 0x58, R_OUT_CH = 0x60, R_OUT_H = 0x68, R_OUT_W = 0x70,
  R_KH = 0x78, R_KW = 0x80, R_SH = 0x88, R_SW = 0x90, R_DH = 0x98, R_DW = 0xA0,
  R_PT = 0xA8, R_PL = 0xB0, R_BIAS = 0xB8, R_DWM = 0xC0,
  R_YCS = 0xC8, R_YCN = 0xD0, R_YGS = 0xD8,             // the y channel pattern (RPU_PLAN §13.2)
  R_FMT = 0xE0, R_XPAD = 0xE8, R_D = 0xF0, R_DY = 0xF8,  // the 8-bit kernel's
  R_WD = 0x100,                                          // blocked weights' δ plane (fmt b6)
};

// ---------------------------------------------------------------------------
// Test case
// ---------------------------------------------------------------------------
struct Case : Cv8Job {
  std::string label;
  std::vector<uint8_t> xv, dv, wv, bv, yv, dyv, wdv;   // fixture data: the regions' bytes (empty: random)
  int  data_mode = 0;
  bool no_oracle = false;                // zero-size job: must write nothing
};

static uint64_t x_elems(const Case& t) { return (uint64_t)t.n * t.ic * t.h * t.w; }
static uint64_t x_bytes(const Case& t) { return x_elems(t) * cv8_xb(t); }
static uint64_t d_bytes(const Case& t) {
  return cv8_xfmt(t) == 1 ? (uint64_t)t.n * cv8_nb(t.ic) * t.h * t.w : 0;
}
static uint64_t w_bytes(const Case& t) { return cv8_w_bytes(t); }
static uint64_t wd_bytes(const Case& t) { return cv8_wblk(t) && !cv8_wbr(t) ? t.oc * cv8_wnb(t) : 0; }
static uint64_t b_bytes(const Case& t) { return 8ull * t.oc; }
static uint64_t y_elems(const Case& t) { return (uint64_t)t.n * t.oc * t.oh * t.ow; }
// bytes from dy to one past the last δ byte (a blocked y: one per 32 elements of y)
static uint64_t dy_span(const Case&);
static uint64_t words_of(uint64_t bytes) { return (bytes + 15) / 16; }
static bool y_pattern(const Case& t) { return cv8_y_pattern(t); }
static uint64_t y_base(const Case& t, uint32_t ni, uint32_t c) { return cv8_y_base(t, ni, c); }
// bytes from y to one past the last one the job writes
static uint64_t y_span(const Case& t) {
  if (!y_pattern(t)) return y_elems(t) * cv8_yb(t);
  uint64_t e = 0;
  for (uint32_t c = 0; c < t.oc; c++) e = std::max(e, y_base(t, 0, c) + (uint64_t)t.oh * t.ow);
  return e * cv8_yb(t);
}
static uint64_t dy_span(const Case& t) {
  if (cv8_ycblk(t)) return (uint64_t)t.n * cv8_nb(t.oc) * t.oh * t.ow;   // [N][ceil(oc / 32)][H][W]
  if (!cv8_yblk(t)) return 0;
  return (y_span(t) + 31) / 32 + 1;
}

static bool in_contract(const Case& t) {
  const uint64_t mt = (t.oc + 15) / 16;
  return t.ic >= 1 && t.ic <= 1024 && t.oc >= 1 && t.oc <= 1280 && t.ow <= 4096 &&
         t.kh >= 1 && t.kh <= 7 && t.kw >= 1 && t.kw <= 7 && t.sh >= 1 && t.sw >= 1 &&
         t.dh >= 1 && t.dw >= 1 && (t.kh == 1 || t.dh < 16) && (t.kw == 1 || t.dw < 64) &&
         (uint64_t)(t.kh - 1) * t.dh < 16 && (uint64_t)(t.kw - 1) * t.dw < 64 &&
         (uint64_t)t.ow * mt * 16 <= 65536 &&
         t.ycn % 16 == 0 && t.ycn <= 1280 && (!y_pattern(t) || t.n == 1 || (!t.ycs && !t.ycn)) &&
         (!cv8_ycblk(t) || (!t.ycs && !t.ycn)) &&           // a y blocked along channels: dense
         cv8_w16_ok(t) &&                                   // int16 weights: int8 x, standard, <= 32 taps
         cv8_wblk_ok(t);                                    // blocked weights (int8, or int16 rounded on load):
                                                            // int8 x, standard, <= 16 taps
}

// The kernel's data words on gmem0, gmem1 and gmem3: its XB (16 on the KV260;
// the wide configuration's 32 or 64, doc/plans/CONV8_WIDE_PLAN.md), from the
// ports' width.
static uint32_t g_xb = 16;

// The kernel's own paths (cv8_core, for the coverage line): the x stream — the
// GEMV geometry past the line buffer, its rows (XB > 16: and x, the δ plane) on
// XB-byte boundaries; at XB 16 one m-tile or two (int8 or paired weights, kw > 1),
// at XB > 16 up to one m-group (MPG 4 tiles) — and the paired planes of int16 weights.
static bool xs_path(const Case& t) {
  const uint32_t mt = (t.oc + 15) / 16;
  return in_contract(t) && !t.dwm && t.kh == 1 && (t.kw == 1 || t.kw == 2 || t.kw == 4) && t.sw == t.kw &&
         (t.kw == 1 || t.dw == 1) && t.pt == 0 && t.pl == 0 && t.sh == 1 && t.w % g_xb == 0 &&
         (g_xb == 16 || (t.x % g_xb == 0 && (cv8_xfmt(t) != 1 || t.d % g_xb == 0))) &&
         (uint64_t)t.ow * t.kw <= t.w && t.oh <= t.h && cv8_xfmt(t) != 2 &&
         (mt == 1 || (mt == 2 && t.kw != 1 && !(cv8_w16(t) && !cv8_wbr(t))) || (g_xb > 16 && mt <= 4));
}
static bool pr_path(const Case& t) { return in_contract(t) && cv8_w16(t) && !cv8_wbr(t) && t.oc <= 8; }
static bool wb_path(const Case& t) { return in_contract(t) && cv8_wblk(t) && !cv8_wbr(t); }
static bool wr_path(const Case& t) { return in_contract(t) && cv8_wbr(t); }

// ---------------------------------------------------------------------------
// Simulation harness
// ---------------------------------------------------------------------------
struct Tb {
  std::unique_ptr<VerilatedContext> ctx;
  std::unique_ptr<VConvKernel8>     top;
  Memory        mem;
  Timing        tim;
  std::mt19937  rng{1};
  AxiReadSlave  rx{}, rw{}, rb{};
  AxiWriteSlave wy{};
  AxiLiteMaster lite{};
  uint64_t      max_cycles = 200'000'000;
  bool          quiet = false;
  bool          skip_oracle = false;
  bool          in_reset = false;
#if VM_TRACE
  std::unique_ptr<TraceT> tfp;
#endif

  Tb(int argc, char** argv) {
    ctx.reset(new VerilatedContext);
    ctx->commandArgs(argc, argv);
    top.reset(new VConvKernel8{ctx.get()});
    auto* T = top.get();
#define RD(port, name) AxiReadSlave{name, &T->m_axi_##port##_ARVALID, &T->m_axi_##port##_ARREADY, \
      &T->m_axi_##port##_ARLEN, &T->m_axi_##port##_ARSIZE, &T->m_axi_##port##_ARBURST,          \
      &T->m_axi_##port##_ARID, &T->m_axi_##port##_ARADDR, &T->m_axi_##port##_RVALID,            \
      &T->m_axi_##port##_RREADY, &T->m_axi_##port##_RLAST, &T->m_axi_##port##_RRESP,            \
      &T->m_axi_##port##_RID, T->m_axi_##port##_RDATA.data(), &mem, &tim, &rng,             \
      (int)sizeof(T->m_axi_##port##_RDATA)}
    rx = RD(gmem0, "gmem0");
    rw = RD(gmem1, "gmem1");
    rb = RD(gmem2, "gmem2");
#undef RD
    wy = {"gmem3", &T->m_axi_gmem3_AWVALID, &T->m_axi_gmem3_AWREADY, &T->m_axi_gmem3_AWLEN,
          &T->m_axi_gmem3_AWSIZE, &T->m_axi_gmem3_AWBURST, &T->m_axi_gmem3_AWADDR,
          &T->m_axi_gmem3_WVALID, &T->m_axi_gmem3_WREADY, &T->m_axi_gmem3_WLAST,
          &T->m_axi_gmem3_WSTRB, T->m_axi_gmem3_WDATA.data(), &T->m_axi_gmem3_BVALID,
          &T->m_axi_gmem3_BREADY, &T->m_axi_gmem3_BRESP, &T->m_axi_gmem3_BID,
          &mem, &tim, &rng, (int)sizeof(T->m_axi_gmem3_WDATA)};
    // the outstanding bursts the IP declares (cv8_pkg *_OUTS, package_ip.tcl;
    // fact rtl.axi_masters)
    rx.outs_limit = 16;  rw.outs_limit = 16;  rb.outs_limit = 2;  wy.outs_limit = 8;
    lite.awvalid = &T->s_axi_ctrl_AWVALID; lite.awready = &T->s_axi_ctrl_AWREADY;
    lite.awaddr  = &T->s_axi_ctrl_AWADDR;  lite.wvalid  = &T->s_axi_ctrl_WVALID;
    lite.wready  = &T->s_axi_ctrl_WREADY;  lite.wstrb   = &T->s_axi_ctrl_WSTRB;
    lite.wdata   = &T->s_axi_ctrl_WDATA;   lite.bvalid  = &T->s_axi_ctrl_BVALID;
    lite.bready  = &T->s_axi_ctrl_BREADY;  lite.arvalid = &T->s_axi_ctrl_ARVALID;
    lite.arready = &T->s_axi_ctrl_ARREADY; lite.araddr  = &T->s_axi_ctrl_ARADDR;
    lite.rvalid  = &T->s_axi_ctrl_RVALID;  lite.rready  = &T->s_axi_ctrl_RREADY;
    lite.rdata   = &T->s_axi_ctrl_RDATA;
    lite.tick    = [this] { tick(); };
    lite.idle_inputs();

    T->m_axi_gmem0_AWREADY = 0; T->m_axi_gmem0_WREADY = 0; T->m_axi_gmem0_BVALID = 0;
    T->m_axi_gmem1_AWREADY = 0; T->m_axi_gmem1_WREADY = 0; T->m_axi_gmem1_BVALID = 0;
    T->m_axi_gmem2_AWREADY = 0; T->m_axi_gmem2_WREADY = 0; T->m_axi_gmem2_BVALID = 0;
    T->m_axi_gmem3_ARREADY = 0; T->m_axi_gmem3_RVALID = 0;
  }

  void tick() {
    auto* T = top.get();
    rx.drive(); rw.drive(); rb.drive(); wy.drive();
    T->ap_clk = 0;
    T->eval();
#if VM_TRACE
    if (tfp) tfp->dump(2 * g_cycle);
#endif
    if (in_reset) {
      T->ap_clk = 1;
      T->eval();
      g_cycle++;
      return;
    }
    rx.sample(); rw.sample(); rb.sample(); wy.sample(); lite.sample();
    if (T->m_axi_gmem0_AWVALID || T->m_axi_gmem0_WVALID || T->m_axi_gmem1_AWVALID ||
        T->m_axi_gmem1_WVALID || T->m_axi_gmem2_AWVALID || T->m_axi_gmem2_WVALID ||
        T->m_axi_gmem3_ARVALID)
      tb_fatal("activity on an unused AXI channel");
    T->ap_clk = 1;
    T->eval();
#if VM_TRACE
    if (tfp) tfp->dump(2 * g_cycle + 1);
#endif
    g_cycle++;
  }

  void reset() {
    in_reset = true;
    top->ap_rst_n = 0;
    for (int i = 0; i < 8; i++) tick();
    in_reset = false;
    auto* T = top.get();
    if (T->m_axi_gmem0_ARVALID || T->m_axi_gmem1_ARVALID || T->m_axi_gmem2_ARVALID ||
        T->m_axi_gmem3_AWVALID || T->m_axi_gmem3_WVALID || T->s_axi_ctrl_BVALID ||
        T->s_axi_ctrl_RVALID || T->__SYM__interrupt)
      tb_fatal("AXI VALID or interrupt still high after reset");
    top->ap_rst_n = 1;
    for (int i = 0; i < 4; i++) tick();
  }

  void wr64(uint16_t reg, uint64_t v) {
    lite.write(reg, (uint32_t)v);
    lite.write(reg + 4, (uint32_t)(v >> 32));
  }

  int U(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }

  // random fill of the regions the job reads: x, the δ plane, the weights
  // (zero in the padding lanes and positions; int16 weights: full range, a
  // tenth at the operand rule's corners; blocked weights: [-128, 127], their
  // δ bytes any byte), the parameter records — a shift that puts y around its
  // range (some outputs saturated, some rounded)
  void fill(Case& t) {
    const int xf = cv8_xfmt(t);
    const uint64_t ne = x_elems(t);
    for (uint64_t i = 0; i < ne; i++) {
      const int mode = t.data_mode == 2 ? (U(0, 3) == 0 ? 1 : 0) : t.data_mode;
      if (xf == 2) mem.wr16(t.x + 2 * i, (uint16_t)(int16_t)(mode ? U(-32768, 32767) : U(-512, 512)));
      else         mem.wr8(t.x + i, (uint8_t)(int8_t)(mode ? U(-128, 127) : U(-24, 24)));
    }
    for (uint64_t i = 0; i < d_bytes(t); i++) mem.wr8(t.d + i, (uint8_t)U(0, 7));
    for (uint64_t i = 0; i < wd_bytes(t); i++)                     // the low 3 bits count
      mem.wr8(t.wdp + i, (uint8_t)(U(0, 3) == 0 ? U(0, 255) : U(0, 3) == 0 ? 7 * U(0, 1) : U(0, 7)));
    for (uint64_t i = 0; i < w_bytes(t); i++) mem.wr8(t.wt + i, 0);
    // int16 weights rounded on load: each (channel, block) at its own magnitude (a right
    // shift of 0-15), a tenth of the elements at the rule's corners (the shifts' thresholds,
    // one past them, -32768, ties)
    std::vector<int> wr_sh;
    if (cv8_wbr(t)) {
      wr_sh.resize((size_t)t.oc * cv8_wnb(t));
      for (auto& v : wr_sh) v = U(0, 15);
    }
    for (uint32_t m = 0; m < t.oc; m++)
      for (uint32_t c = (t.dwm ? m : 0); c < (t.dwm ? m + 1 : t.ic); c++)
        for (uint32_t khi = 0; khi < t.kh; khi++)
          for (uint32_t kwi = 0; kwi < t.kw; kwi++)
            if (cv8_wbr(t) && !t.dwm) {
              const int bs = wr_sh[(size_t)m * cv8_wnb(t) + cv8_wblock(t, c, khi, kwi)];
              int v;
              if (U(0, 9) == 0) {
                const int dd = U(0, 7);
                const int th = (int)cv8_wbr_thresh(dd);
                switch (U(0, 5)) {
                  case 0:  v = th; break;
                  case 1:  v = -th - U(0, 1); break;
                  case 2:  v = th + 1; break;
                  case 3:  v = -32768; break;
                  case 4:  v = ((U(-127, 127) << 1) | 1) << (7 - dd); break;    // a tie at d
                  default: v = 32767;
                }
                v = std::max(-32768, std::min(32767, v));
              } else {
                v = U(-32768, 32767) >> bs;
              }
              mem.wr16(t.wt + cv8_w_index(t, m, c, khi, kwi), (uint16_t)(int16_t)v);
            } else if (cv8_w16(t) && !t.dwm) {
              // the operand rule's corners: saturation and a low byte 0x80
              static const int16_t corner[] = {-32768, -32767, -32641, -32640, -32639, -32638,
                                               32767, 32766, 32640, 32639, 32638, -128, 128, 0x80,
                                               -0x80 - 256, 0x7F80, -0x7F80};
              const int mode = U(0, 9);
              const int16_t v = mode == 0 ? corner[U(0, (int)(sizeof corner / sizeof *corner) - 1)]
                              : mode == 1 ? (int16_t)((U(-128, 127) * 256) | 0x80)
                              : (int16_t)U(-32768, 32767);
              mem.wr16(t.wt + cv8_w_index(t, m, c, khi, kwi), (uint16_t)v);
            } else {
              mem.wr8(t.wt + cv8_w_index(t, m, c, khi, kwi),     // symmetric: the packed pair;
                      (uint8_t)(int8_t)(cv8_wblk(t) ? U(-128, 127) : U(-127, 127)));   // blocked: -128 too
            }
    const double xmag = xf == 2 ? (t.data_mode ? 18000.0 : 300.0)
                                : (t.data_mode ? 70.0 : 14.0) * (xf == 1 ? 16.0 : 128.0);
    const double taps = (double)(t.dwm ? 1 : t.ic) * t.kh * t.kw;
    const double amag = std::sqrt(std::max(1.0, taps)) * xmag *
                        (cv8_wbr(t) ? 4000.0 : (cv8_w16(t) ? 18900.0 : 73.0) * (cv8_wblk(t) ? 16.0 : 1.0));
    const int cbits = cv8_yb(t) == 2 ? 15 : 7;
    const int s0 = std::max(0, (int)std::lround(std::log2(std::max(1.0, amag))) - cbits);
    const int bmode = U(0, 2);
    for (uint32_t m = 0; m < t.oc; m++) {
      const uint64_t r = t.b + 8ull * m;
      int32_t bias = 0;
      if (bmode == 1) bias = U(-(1 << 20), 1 << 20);
      if (bmode == 2) bias = (int32_t)rng();
      int sft = s0 + U(-3, 3);
      if (U(0, 40) == 0) sft = U(0, 39);
      sft = std::min(39, std::max((cv8_yblk(t) || cv8_ycblk(t)) ? 8 : 0, sft));   // a blocked y: shifts >= 8
      for (int k = 0; k < 4; k++) mem.wr8(r + k, (uint8_t)(bias >> (8 * k)));
      mem.wr8(r + 4, (uint8_t)sft);
      for (int k = 5; k < 8; k++) mem.wr8(r + k, 0);
    }
  }

  // Runs one case; returns the kernel cycle count (0 on failure).
  uint64_t run(Case& t) {
    const uint64_t yw = words_of(y_span(t)) + 1;

    // ---- place data -----------------------------------------------------------------
    if (!t.yv.empty()) {
      for (size_t i = 0; i < t.xv.size(); i++) mem.wr8(t.x + i, t.xv[i]);
      for (size_t i = 0; i < t.dv.size(); i++) mem.wr8(t.d + i, t.dv[i]);
      for (size_t i = 0; i < t.wv.size(); i++) mem.wr8(t.wt + i, t.wv[i]);
      for (size_t i = 0; i < t.bv.size(); i++) mem.wr8(t.b + i, t.bv[i]);
      for (size_t i = 0; i < t.wdv.size(); i++) mem.wr8(t.wdp + i, t.wdv[i]);
    } else if (in_contract(t) && !t.no_oracle) {
      fill(t);
    }
    for (uint64_t i = 0; i < 16 * yw; i++) mem.wr8(t.y + i, (uint8_t)(0xDE ^ (i & 1)));   // poison
    for (uint64_t i = 0; i < dy_span(t) + 16; i++) mem.wr8(t.dy + i, 0xA5);

    // ---- the oracle on the same image ---------------------------------------------
    std::vector<int32_t> ref;
    std::vector<uint8_t> dref;
    const bool expect_none = t.no_oracle || !in_contract(t);
    const uint32_t yb = cv8_yb(t);
    if (!skip_oracle && !expect_none) {
      cv8_reference(mem, t, ref, &dref);
      if (!t.dyv.empty())
        for (size_t i = 0; i < dref.size(); i++)
          if (i >= t.dyv.size() || t.dyv[i] != dref[i])
            tb_fatal("%s: the oracle's delta disagrees with the specification at %zu", t.label.c_str(), i);
      if (!t.yv.empty()) {
        if (t.yv.size() < ref.size() * yb)
          tb_fatal("%s: y.hex has %zu bytes, expected %zu", t.label.c_str(), t.yv.size(), ref.size() * yb);
        for (size_t i = 0; i < ref.size(); i++) {
          const int32_t f = yb == 2 ? (int16_t)(t.yv[2 * i] | (t.yv[2 * i + 1] << 8)) : (int8_t)t.yv[i];
          if (f != ref[i])
            tb_fatal("%s: the oracle disagrees with the specification at %zu (%d vs %d)",
                     t.label.c_str(), i, ref[i], f);
        }
      }
    }

    // ---- run ------------------------------------------------------------------------------
    mem.written.clear();
    wr64(R_X, t.x); wr64(R_W, t.wt); wr64(R_B, t.b); wr64(R_Y, t.y); wr64(R_D, t.d); wr64(R_DY, t.dy);
    // wd only where the job reads it (the write model's B delay follows the cycle count, so
    // the other jobs keep their timing)
    if (cv8_wblk(t)) wr64(R_WD, t.wdp);
    lite.write(R_BATCH, t.n); lite.write(R_IN_CH, t.ic); lite.write(R_IN_H, t.h);
    lite.write(R_IN_W, t.w); lite.write(R_OUT_CH, t.oc); lite.write(R_OUT_H, t.oh);
    lite.write(R_OUT_W, t.ow); lite.write(R_KH, t.kh); lite.write(R_KW, t.kw);
    lite.write(R_SH, t.sh); lite.write(R_SW, t.sw); lite.write(R_DH, t.dh); lite.write(R_DW, t.dw);
    lite.write(R_PT, t.pt); lite.write(R_PL, t.pl); lite.write(R_BIAS, 1);
    lite.write(R_DWM, t.dwm);
    lite.write(R_YCS, t.ycs); lite.write(R_YCN, t.ycn); lite.write(R_YGS, t.ygs);   // always: they persist
    lite.write(R_FMT, t.fmt); lite.write(R_XPAD, (uint32_t)t.xpad & 0xFFFF);
    lite.write(R_GIE, 1); lite.write(R_IER, 1);
    if (lite.read(R_IN_CH) != t.ic || lite.read(R_Y) != (uint32_t)t.y || lite.read(R_DWM) != t.dwm ||
        lite.read(R_W + 4) != (uint32_t)(t.wt >> 32) || lite.read(R_DW) != t.dw ||
        lite.read(R_YCS) != t.ycs || lite.read(R_YCN) != t.ycn || lite.read(R_YGS) != t.ygs ||
        lite.read(R_FMT) != t.fmt || lite.read(R_D) != (uint32_t)t.d || lite.read(R_DY) != (uint32_t)t.dy ||
        (cv8_wblk(t) && (lite.read(R_WD) != (uint32_t)t.wdp || lite.read(R_WD + 4) != (uint32_t)(t.wdp >> 32))))
      tb_fatal("register read-back mismatch");
    if (!(lite.read(R_CTRL) & 4)) tb_fatal("kernel not idle before start");

    char geo[220];
    int gl = std::snprintf(geo, sizeof geo, "%u %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u",
                           t.n, t.ic, t.h, t.w, t.oc, t.oh, t.ow, t.kh, t.kw, t.sh, t.sw, t.dh, t.dw,
                           t.pt, t.pl, t.fmt, t.dwm);
    if (y_pattern(t))
      std::snprintf(geo + gl, sizeof geo - gl, " %u %u %u", t.ycs, t.ycn, t.ygs);
    if (getenv("CV8_DUMP")) std::fprintf(stderr, "START %s  --case \"%s\" xpad %d\n", t.label.c_str(), geo, t.xpad);
    lite.write(R_CTRL, 1);
    const uint64_t t0 = g_cycle;
    while (!top->__SYM__interrupt) {
      tick();
      if (g_cycle - t0 > max_cycles) {
        // the kernel is stuck mid-job: nothing after this is meaningful
        std::printf("TIMEOUT %s after %llu cycles  (--case \"%s\")\n", t.label.c_str(),
                    (unsigned long long)(g_cycle - t0), geo);
        std::exit(1);
      }
    }
    const uint64_t done_at = g_cycle;
    const uint32_t ctrl = lite.read(R_CTRL);
    if (!(ctrl & 2)) tb_fatal("interrupt without ap_done (ctrl %x)", ctrl);
    if (!(ctrl & 4)) tb_fatal("not idle after done (ctrl %x)", ctrl);
    if (lite.read(R_CTRL) & 2) tb_fatal("ap_done not cleared on read");
    if (!(lite.read(R_ISR) & 1)) tb_fatal("ISR done bit not set");
    lite.write(R_ISR, 1);
    for (int i = 0; i < 4; i++) tick();
    if (top->__SYM__interrupt) tb_fatal("interrupt still asserted after ISR clear");
    if (!rx.idle() || !rw.idle() || !rb.idle() || !wy.idle())
      tb_fatal("AXI traffic outstanding after ap_done (x %d, w %d, b %d bursts; y %d bursts, %d B due)",
               (int)rx.q.size(), (int)rw.q.size(), (int)rb.q.size(), (int)wy.aw.size(),
               (int)wy.b_due.size());

    // ---- check --------------------------------------------------------------------------
    size_t bad = 0;
    auto report = [&](uint64_t e, int32_t got, int32_t exp) {
      if (bad < 5)
        std::fprintf(stderr, "  MISMATCH %s elem %llu got=%d exp=%d\n", t.label.c_str(),
                     (unsigned long long)e, got, exp);
      bad++;
    };
    const uint64_t ohw = (uint64_t)t.oh * t.ow;
    if (!expect_none && !skip_oracle)
      for (uint32_t ni = 0; ni < t.n; ni++)
        for (uint32_t c = 0; c < t.oc; c++)
          for (uint64_t q = 0; q < ohw; q++) {
            const uint64_t at = t.y + yb * (y_base(t, ni, c) + q);
            const int32_t got = yb == 2 ? (int16_t)mem.rd16(at) : (int8_t)mem.rd8(at);
            const int32_t exp = ref[((size_t)ni * t.oc + c) * ohw + q];
            if (getenv("CV8_DUMP")) std::fprintf(stderr, "  y[%u][%u][%llu] got=%d exp=%d\n", ni, c,
                                                 (unsigned long long)q, got, exp);
            if (got != exp) report(((uint64_t)ni * t.oc + c) * ohw + q, got, exp);
          }
    if (!expect_none && !skip_oracle && cv8_yblk(t))   // a blocked y's δ bytes
      for (uint32_t ni = 0; ni < t.n; ni++)
        for (uint32_t c = 0; c < t.oc; c++)
          for (uint64_t b = 0; b < cv8_nyb(t); b++) {
            const uint64_t at = t.dy + (y_base(t, ni, c) + 32 * b) / 32;
            const int32_t got = mem.rd8(at), exp = dref[((size_t)ni * t.oc + c) * cv8_nyb(t) + b];
            if (got != exp || !mem.was_written(at)) {
              if (bad < 5)
                std::fprintf(stderr, "  MISMATCH %s delta [%u][%u][%llu] got=%d exp=%d%s\n", t.label.c_str(),
                             ni, c, (unsigned long long)b, got, exp, mem.was_written(at) ? "" : " (not written)");
              bad++;
            }
            mem.unmark(at);
          }
    if (!expect_none && !skip_oracle && cv8_ycblk(t))  // the δ bytes of a y blocked along channels
      for (uint64_t i = 0; i < dy_span(t); i++) {
        const uint64_t at = t.dy + i;
        const int32_t got = mem.rd8(at), exp = dref[i];
        if (got != exp || !mem.was_written(at)) {
          if (bad < 5)
            std::fprintf(stderr, "  MISMATCH %s delta [%llu] got=%d exp=%d%s\n", t.label.c_str(),
                         (unsigned long long)i, got, exp, mem.was_written(at) ? "" : " (not written)");
          bad++;
        }
        mem.unmark(at);
      }
    if (!expect_none)                                   // the planes the job writes (no gap)
      for (uint32_t ni = 0; ni < t.n; ni++)
        for (uint32_t c = 0; c < t.oc; c++)
          for (uint64_t i = 0; i < yb * ohw; i++) mem.unmark(t.y + yb * y_base(t, ni, c) + i);
    size_t stray = 0;
    for (auto& kv : mem.written)
      for (int i = 0; i < 4096; i++)
        if (kv.second[i]) {
          if (stray < 3)
            std::fprintf(stderr, "  STRAY WRITE %s at %llx\n", t.label.c_str(),
                         (unsigned long long)((kv.first << 12) + i));
          stray++;
        }

    const uint64_t cyc = done_at - t0;
    if (bad || stray) {
      std::printf("FAIL  %-44s  %zu wrong, %zu stray bytes  (--case \"%s\")\n", t.label.c_str(), bad,
                  stray, geo);
      return 0;
    }
    if (!quiet)
      std::printf("PASS  %-44s  %s  %llu cyc\n", t.label.c_str(), geo, (unsigned long long)cyc);
    return std::max<uint64_t>(cyc, 1);
  }
};

// ---------------------------------------------------------------------------
// Case construction
// ---------------------------------------------------------------------------
static uint64_t g_region = 0x0000'0008'0000'0000ull;   // above 4 GiB

static void place(Case& t, std::mt19937& rng) {
  auto next = [&](uint64_t words) {
    uint64_t base = g_region;
    g_region += (16 * (words + 2) + 0x10000) & ~0xFFFull;
    g_region += 0x1000 * (rng() % 4) + 16 * (rng() % 256);
    g_region &= ~15ull;
    return base;
  };
  t.x  = next(words_of(std::max<uint64_t>(x_bytes(t), t.xv.size())) + 1);
  t.d  = next(words_of(std::max<uint64_t>(d_bytes(t), t.dv.size())) + 1);
  // wider ports: half the time x and the δ plane on XB-byte boundaries, where
  // the kernel streams a GEMV's x in XB-byte words (the regions' gaps are
  // 64 KiB)
  if (g_xb > 16 && rng() % 2) {
    t.x = (t.x + g_xb - 1) & ~(uint64_t)(g_xb - 1);
    t.d = (t.d + g_xb - 1) & ~(uint64_t)(g_xb - 1);
  }
  t.wt = next(words_of(std::max<uint64_t>(w_bytes(t), t.wv.size())) + 1);
  t.b  = next(words_of(std::max<uint64_t>(b_bytes(t), t.bv.size())) + 1);
  t.y  = next(words_of(y_span(t)) + 1);
  t.dy = next(words_of(dy_span(t)) + 1);
  // blocked weights' δ plane last, and only for them: the other jobs keep their places.
  // Half the time it starts 1 to 8 words before a 4 KiB boundary, so that the δ runs
  // that straddle it take the loader's two one-word bursts
  if (cv8_wblk(t)) {
    t.wdp = next(words_of(std::max<uint64_t>(wd_bytes(t), t.wdv.size())) + 1);
    if (rng() % 2) t.wdp = ((t.wdp + 0x1000) & ~0xFFFull) - 16 * (1 + rng() % 8);
  }
}

static uint32_t out_dim(uint32_t in, uint32_t pad0, uint32_t pad1, uint32_t k, uint32_t d, uint32_t s) {
  const int64_t v = (int64_t)in + pad0 + pad1 - (int64_t)(k - 1) * d - 1;
  return v < 0 ? 0 : (uint32_t)(v / s + 1);
}

// A random job inside the contract — standard, depthwise, MatMul-on-ConvKernel
// shapes, chunked, m-grouped, ow-tiled — sometimes outside it or of zero size.
// A third are GEMVs in P4's roles (1 x kw at stride kw, few output channels):
// the x stream and the paired planes of int16 weights, and their edges.
static Case random_case(std::mt19937& rng) {
  auto U = [&](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
  Case t;
  bool gemv = false;
  for (int tries = 0; tries < 10000; tries++) {
    t = Case();
    const uint32_t kind = U(0, 39);
    t.n    = (U(0, 5) == 0) ? U(2, 3) : 1;
    // a quarter of the jobs aim at a blocked y: out_w a multiple of 32 (the
    // attention's P.V as a MatMul on ConvKernel, or a 'same' conv 32k wide)
    const bool want_blk = (U(0, 3) == 0);
    gemv = (U(0, 2) == 0);
    const uint32_t shape = want_blk ? (U(0, 2) == 0 ? 2 + U(2, 9) : 0) : U(0, 11);
    if (gemv) {
      // kw 1 / 2 / 4 (kw 3: the line buffer's path); out_w mostly whole words of
      // the input row (16 / kw pixels), at times not (the line buffer's path), at
      // times past XS_ROW bytes (several ow-tiles); now and then a wider input
      // or fewer output rows than input rows (still the stream)
      static const uint32_t kws[] = {1, 2, 4, 4, 4, 3};
      t.kh = 1; t.kw = kws[U(0, 5)]; t.sh = 1; t.sw = t.kw;
      t.ic = (U(0, 2) == 0) ? U(1, 40) : 16 * U(1, 8);
      t.oc = (U(0, 3) == 0) ? U(9, 40) : U(1, 8);
      const uint32_t q = (t.kw == 3) ? 1 : 16 / t.kw;
      const uint32_t v = U(0, 9);
      t.ow = (v == 0) ? U(1, 70) : (v == 1) ? q * U(9, 20) : q * U(1, 8);
      // wider ports: half the time rows of whole XB-byte words
      if (g_xb > 16 && t.kw != 3 && U(0, 1) == 0) {
        const uint32_t qx = g_xb / t.kw;
        t.ow = (t.ow + qx - 1) / qx * qx;
      }
      t.w  = t.kw * t.ow + ((U(0, 7) == 0) ? 16 * U(1, 2) : 0);
      t.h  = (v == 1) ? U(1, 3) : U(1, 20);
      t.oh = (U(0, 7) == 0) ? U(1, t.h) : t.h;
    } else if (shape == 0) {                             // MatMul on ConvKernel: 1 x kw, stride (1, kw)
      t.kh = 1; t.kw = U(1, 4); t.sh = 1; t.sw = t.kw;
      t.ic = 16 * U(1, 6) / t.kw; if (t.ic == 0) t.ic = 1;
      t.oc = U(2, 90);
      t.h  = U(1, 12); t.w = t.kw * ((want_blk || U(0, 2) == 0) ? 32 * U(1, 3) : U(1, 40));
    } else if (shape == 1) {                             // the same, wide: up to the channel bounds
      t.kh = 1; t.kw = U(1, 4); t.sh = 1; t.sw = t.kw;
      t.ic = (U(0, 1) ? 16 * U(1, 64) : U(17, 1024)) / t.kw; if (t.ic == 0) t.ic = 1;
      t.oc = (U(0, 3) == 0) ? U(1100, 1280) : U(65, 600);
      t.h  = U(1, 3); t.w = t.kw * U(1, 4);
    } else {
      t.dwm = (shape <= 3);
      t.kh  = (U(0, 2) == 0) ? U(1, 7) : (U(0, 1) ? 3 : 1);
      t.kw  = (U(0, 3) == 0) ? U(1, 7) : t.kh;
      t.dh  = (t.kh > 1 && U(0, 4) == 0) ? U(2, 15 / (t.kh - 1)) : 1;
      t.dw  = (t.kw > 1 && U(0, 4) == 0) ? U(2, std::min<uint32_t>(10, 63 / (t.kw - 1))) : 1;
      t.sh  = (U(0, 5) == 0) ? U(3, 6) : U(1, 2);
      t.sw  = (U(0, 5) == 0) ? U(3, 9) : U(1, 2);
      if (t.dwm) { t.ic = t.oc = (U(0, 2) == 0) ? U(17, 40) : U(1, 16); }
      else {
        t.ic = (U(0, 2) == 0) ? U(17, 70) : U(1, 16);
        t.oc = (U(0, 3) == 0) ? U(65, 100) : ((U(0, 1)) ? U(17, 64) : U(1, 16));
      }
      t.h = (U(0, 3) == 0) ? U(1, 6) : U(4, 24);
      t.w = (U(0, 5) == 0) ? U(65, 140) : ((U(0, 3) == 0) ? U(1, 9) : U(4, 40));
      const uint32_t rh = (t.kh - 1) * t.dh, rw = (t.kw - 1) * t.dw;
      t.pt = U(0, rh); t.pl = U(0, rw);
      uint32_t pb = U(0, rh), pr = U(0, rw);
      if (want_blk) {                                    // stride 1 across, out_w = in_w = 32k
        t.sw = 1; t.w = 32 * U(1, 3); pr = rw - t.pl;
      }
      t.oh = out_dim(t.h, t.pt, pb, t.kh, t.dh, t.sh);
      t.ow = out_dim(t.w, t.pl, pr, t.kw, t.dw, t.sw);
    }
    if (shape <= 1 && !gemv) { t.oh = t.h; t.ow = t.w / t.kw; }
    if (t.oh == 0 || t.ow == 0) continue;
    if (kind == 0) {                                     // outside the contract
      switch (U(0, 3)) {
        case 0: t.kh = 8; break;
        case 1: t.kw = 9; break;
        case 2: t.kh = 3; t.dh = 8; break;
        default: t.oc = 70; t.ow = 1000; break;
      }
    } else if (kind == 1) {                              // a zero size: no job
      switch (U(0, 3)) { case 0: t.n = 0; break; case 1: t.ic = 0; break;
                         case 2: t.oh = 0; break; default: t.ow = 0; }
      t.no_oracle = true;
    }
    if (!t.no_oracle && U(0, 3) == 0) {                  // the y channel pattern (RPU_PLAN §13.2)
      const uint32_t hw = t.oh * t.ow, tiles = (t.oc + 15) / 16;
      switch (U(0, 2)) {
        case 0: {                                        // attention: the groups' planes side by side per row
          t.ycn = 16 * U(1, tiles);
          const uint32_t g = (t.oc + t.ycn - 1) / t.ycn;
          t.ygs = hw + U(0, 20);
          t.ycs = g * t.ygs + U(0, 30);
          break;
        }
        case 1: t.ycs = hw + U(0, 100); break;           // one group, a gap after every plane
        default:                                         // blocks of y_cn planes
          t.ycn = 16 * U(1, tiles);
          t.ycs = hw + U(0, 9);
          t.ygs = t.ycn * t.ycs + U(0, 50);
      }
      if (U(0, 9) == 0) t.ycn += 8;                      // outside the contract: part of an m-tile
      if (t.n > 1 && U(0, 1)) t.n = 1;                   // else outside it: a pattern needs one image
    }
    if (!t.no_oracle && in_contract(t) && (uint64_t)t.ow * ((t.oc + 15) / 16) * 16 > 65536) continue;
    if (y_span(t) > 600000) continue;
    // keep the job small: elements and MAC instants
    const uint64_t inst = (uint64_t)t.n * t.oh * ((t.ow + 1) / 2) * t.kh * t.kw *
                          (t.dwm ? (t.oc + 15) / 16 : ((t.oc + 15) / 16) * ((t.ic + 15) / 16));
    if (x_elems(t) + y_elems(t) > 300000 || inst > 400000 ||
        (in_contract(t) && w_bytes(t) > 3000000)) continue;
    break;
  }
  t.data_mode = (int)U(0, 2);
  // the formats: x int8 static / blocked / int16, y int8 / int16; the padding
  // value: 0, the offset tensors' -128 * 2^7, or any value the format holds
  // (an int8 x's byte * 2^7, any 16-bit value for an int16 x).  A GEMV's x is
  // mostly int8 (the stream's)
  t.fmt = (gemv ? ((U(0, 7) == 0) ? 2 : U(0, 1)) : U(0, 2)) | (U(0, 1) << 2);
  // a blocked y (blocks of 32 pixels): y int8, every plane's start and every
  // chunk's first pixel on a block — out_w a multiple of 32, the y pattern's
  // strides too
  if (!t.no_oracle && in_contract(t) && t.ow % 32 == 0 &&
      (!y_pattern(t) || ((t.ycs % 32) == 0 && (t.ygs % 32) == 0)) && U(0, 1) == 0)
    t.fmt = (t.fmt & 3) | 8;
  // a y blocked along channels (blocks of 32 channels of a pixel): y int8 and
  // dense — with the y pattern, outside the contract (the job writes nothing)
  else if (!t.no_oracle && (!y_pattern(t) ? U(0, 3) == 0 : U(0, 15) == 0))
    t.fmt = t.fmt | 16;                                // with b2 (y int16): an int16 y, unblocked
  // int16 conv weights (fmt b5): a quarter of the standard jobs with an int8
  // x, half the GEMVs; a few outside the contract (an int16 x, depthwise, more
  // than 32 taps)
  if (!t.no_oracle) {
    if (!t.dwm && (t.fmt & 3) != 2 && t.kh * t.kw <= 32 ? U(0, gemv ? 1 : 3) == 0 : U(0, 19) == 0)
      t.fmt |= 32;
  }
  // blocked int8 conv weights (fmt b6, P4's int8 A): a third of the standard jobs with
  // int8 weights and x and at most 16 taps (half the int8-weight GEMVs); a few outside
  // the contract (int16 weights or x, depthwise, more than 16 taps)
  if (!t.no_oracle) {
    const bool ok = !t.dwm && (t.fmt & 3) != 2 && !(t.fmt & 32) && t.kh * t.kw <= 16;
    if (ok ? U(0, gemv ? 1 : 2) == 0 : U(0, 29) == 0) t.fmt |= 64;
    // int16 weights rounded on load (fmt b5 + b6, P4's int16 A read as int8 blocks): half
    // the int16-weight jobs inside fmt b6's contract, a few outside it
    const bool okr = !t.dwm && (t.fmt & 3) != 2 && t.kh * t.kw <= 16;
    if ((t.fmt & 32) && (okr ? U(0, 1) == 0 : U(0, 9) == 0)) t.fmt |= 64;
  }
  switch (U(0, 5)) {
    case 0:  t.xpad = -16384; break;
    case 1:  t.xpad = (t.fmt & 3) == 2 ? (int16_t)U(0, 65535) : (int16_t)(((int)U(0, 255) - 128) * 128); break;
    default: t.xpad = 0;
  }
  char buf[128];
  std::snprintf(buf, sizeof buf, "rand_%s%s%s%ux%ux%ux%u_%u_k%ux%u_s%ux%u_f%u", gemv ? "gv" : "",
                t.dwm ? "dw" : "", y_pattern(t) ? "yp" : "", t.n, t.ic, t.h, t.w, t.oc, t.kh, t.kw,
                t.sh, t.sw, t.fmt);
  t.label = buf;
  return t;
}

// ---------------------------------------------------------------------------
// Fixtures: manifest.txt + test_NN_{x,d,w,b,y,dy,wd}.hex (scripts/gen_fixtures.py): 16
// bytes a line as 32 hex digits, byte 0 first (a region's last line may be short).
// ---------------------------------------------------------------------------
static std::vector<uint8_t> read_hex(const std::string& path) {
  std::ifstream f(path);
  if (!f) tb_fatal("cannot open %s", path.c_str());
  std::vector<uint8_t> v;
  std::string line;
  while (std::getline(f, line))
    for (size_t i = 0; i + 1 < line.size(); i += 2)
      v.push_back((uint8_t)std::stoul(line.substr(i, 2), nullptr, 16));
  return v;
}

static std::vector<Case> load_fixtures(const std::string& dir) {
  std::ifstream f(dir + "/manifest.txt");
  if (!f) tb_fatal("cannot open %s/manifest.txt", dir.c_str());
  std::vector<Case> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    std::vector<std::string> tok;
    std::string s;
    while (is >> s) tok.push_back(s);
    if (tok.size() < 23) tb_fatal("bad manifest line: %s", line.c_str());
    Case t;
    const int idx = std::stoi(tok[0]);
    // idx batch in_ch in_h in_w out_ch out_h out_w kh kw sh sw dh dw pt pl fmt is_dw
    //     y_cs y_cn y_gs xpad label
    uint32_t* f20[] = {&t.n, &t.ic, &t.h, &t.w, &t.oc, &t.oh, &t.ow, &t.kh, &t.kw, &t.sh, &t.sw,
                       &t.dh, &t.dw, &t.pt, &t.pl, &t.fmt, &t.dwm, &t.ycs, &t.ycn, &t.ygs};
    for (int i = 0; i < 20; i++) *f20[i] = (uint32_t)std::stoul(tok[1 + i]);
    t.xpad = (int32_t)std::stol(tok[21]);
    t.label = "fx" + tok[0] + "_" + tok.back();
    if (t.label.size() > 44) t.label.resize(44);
    char pre[32];
    std::snprintf(pre, sizeof pre, "/test_%02d_", idx);
    t.xv = read_hex(dir + pre + "x.hex");
    if (cv8_xfmt(t) == 1) t.dv = read_hex(dir + pre + "d.hex");
    t.wv = read_hex(dir + pre + "w.hex");
    t.bv = read_hex(dir + pre + "b.hex");
    t.yv = read_hex(dir + pre + "y.hex");
    if (cv8_yblk(t) || cv8_ycblk(t)) t.dyv = read_hex(dir + pre + "dy.hex");
    if (cv8_wblk(t) && !cv8_wbr(t)) t.wdv = read_hex(dir + pre + "wd.hex");
    out.push_back(std::move(t));
  }
  return out;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  std::string fixtures, trace, one_case, case_file, only, timing = "rand";
  bool no_oracle = false;
  int n_random = 0;
  unsigned seed = 1;
  bool perf = false, quiet = false;
  uint64_t max_cycles = 200'000'000;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&] { if (i + 1 >= argc) tb_fatal("missing value for %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--fixtures") fixtures = next();
    else if (a == "--random") n_random = std::stoi(next());
    else if (a == "--seed") seed = (unsigned)std::stoul(next());
    else if (a == "--timing") timing = next();
    else if (a == "--case") one_case = next();
    else if (a == "--perf") perf = true;
    else if (a == "--quiet") quiet = true;
    else if (a == "--only") only = next();
    else if (a == "--case-file") case_file = next();
    else if (a == "--no-oracle") no_oracle = true;
    else if (a == "--max-cycles") max_cycles = std::stoull(next());
    else if (a == "--trace") trace = next();
    else if (a.rfind("+verilator", 0) == 0) {}
    else tb_fatal("unknown argument %s", a.c_str());
  }

  Tb tb(argc, argv);
  g_xb = (uint32_t)tb.rx.nb;
  tb.rng.seed(seed);
  tb.max_cycles = max_cycles;
  tb.quiet = quiet;
  tb.skip_oracle = no_oracle;
  std::mt19937 crng(seed * 7919u + 13);
  auto set_timing = [&](const std::string& mode) {
    if (mode == "fast") tb.tim = Timing{1, 1, 1, 1, 1, 24, 24};
    else if (mode == "slow") tb.tim = Timing{0.3, 0.4, 0.3, 0.4, 0.5, 40, 200};
    else {
      auto P = [&] { return std::uniform_real_distribution<double>(0.25, 1.0)(crng); };
      int lmin = (int)(crng() % 60) + 2;
      tb.tim = Timing{P(), P(), P(), P(), P(), lmin, lmin + (int)(crng() % 120)};
    }
  };
#if VM_TRACE
  if (!trace.empty()) {
    Verilated::traceEverOn(true);
    tb.tfp.reset(new TraceT);
    tb.top->trace(tb.tfp.get(), 99);
    tb.tfp->open(trace.c_str());
  }
#endif
  tb.reset();

  std::vector<Case> cases;
  if (!fixtures.empty())
    for (auto& t : load_fixtures(fixtures)) cases.push_back(std::move(t));
  auto parse_case = [](const std::string& line, const char* label) {
    std::istringstream is(line);
    Case t;
    is >> t.n >> t.ic >> t.h >> t.w >> t.oc >> t.oh >> t.ow >> t.kh >> t.kw >> t.sh >> t.sw >> t.dh
       >> t.dw >> t.pt >> t.pl >> t.fmt >> t.dwm;
    if (!is) tb_fatal("bad case geometry: %s", line.c_str());
    std::vector<std::string> rest;                     // [y_cs y_cn y_gs] [label]
    for (std::string w; is >> w;) rest.push_back(w);
    auto num = [](const std::string& w) { return !w.empty() && w.find_first_not_of("0123456789") == std::string::npos; };
    size_t k = 0;
    if (rest.size() >= 3 && num(rest[0]) && num(rest[1]) && num(rest[2])) {
      t.ycs = (uint32_t)std::stoul(rest[0]); t.ycn = (uint32_t)std::stoul(rest[1]);
      t.ygs = (uint32_t)std::stoul(rest[2]); k = 3;
    }
    t.label = (k < rest.size()) ? rest[k] : label;
    if (t.label.size() > 44) t.label.resize(44);
    return t;
  };
  if (!one_case.empty()) cases.push_back(parse_case(one_case, "case"));
  if (!case_file.empty()) {
    std::ifstream f(case_file);
    if (!f) tb_fatal("cannot open %s", case_file.c_str());
    std::string line;
    while (std::getline(f, line))
      if (line.find_first_not_of(" \t") != std::string::npos && line[line.find_first_not_of(" \t")] != '#')
        cases.push_back(parse_case(line, "case"));
  }
  if (perf) {
    // the ConvKernel benchmarks of run_remote_perf.py (perf_config.json.example)
    auto add = [&](const char* l, uint32_t n, uint32_t ic, uint32_t hw, uint32_t oc, uint32_t k,
                   uint32_t s, uint32_t p, uint32_t dwm) {
      Case t;
      t.label = l; t.n = n; t.ic = ic; t.h = t.w = hw; t.oc = oc; t.kh = t.kw = k;
      t.sh = t.sw = s; t.pt = t.pl = p; t.dwm = dwm;
      t.oh = out_dim(hw, p, p, k, 1, s); t.ow = out_dim(hw, p, p, k, 1, s);
      t.fmt = 1;                                         // blocked int8 x, int8 y
      cases.push_back(t);
    };
    add("perf_3x3-1ch-28x28-32out",     1,   1, 28,  32, 3, 1, 1, 0);
    add("perf_3x3-1ch-28x28-32out-b16", 16,  1, 28,  32, 3, 1, 1, 0);
    add("perf_3x3-64ch-56x56",          1,  64, 56,  64, 3, 1, 1, 0);
    add("perf_3x3-64ch-56x56-s2",       1,  64, 56,  64, 3, 2, 1, 0);
    add("perf_3x3-64ch-28x28",          1,  64, 28,  64, 3, 1, 1, 0);
    add("perf_1x1-64to128-56x56",       1,  64, 56, 128, 1, 1, 0, 0);
    add("perf_1x1-128to256-28x28",      1, 128, 28, 256, 1, 1, 0, 0);
    add("perf_5x5-16ch-28x28",          1,  16, 28,  16, 5, 1, 2, 0);
    add("perf_dw-3x3-32ch-28x28",       1,  32, 28,  32, 3, 1, 1, 1);
    add("perf_dw-3x3-64ch-56x56",       1,  64, 56,  64, 3, 1, 1, 1);
  }
  for (int i = 0; i < n_random; i++) cases.push_back(random_case(crng));
  if (cases.empty()) tb_fatal("nothing to run (use --fixtures, --random, --case or --perf)");

  if (!only.empty()) {
    std::vector<Case> sel;
    std::istringstream is(only);
    std::string tok;
    while (std::getline(is, tok, ','))
      if (!tok.empty()) {
        const size_t k = std::stoul(tok);
        if (k >= cases.size()) tb_fatal("--only %zu: only %zu cases", k, cases.size());
        sel.push_back(cases[k]);
      }
    cases.swap(sel);
  }

  int pass = 0, fail = 0, n_xs = 0, n_pr = 0, n_wb = 0, n_wr = 0;
  for (auto& t : cases) {
    set_timing(perf ? "fast" : timing);
    place(t, crng);
    tb.mem.clear();
    if (tb.run(t)) pass++;
    else fail++;
    if (!t.no_oracle) {
      n_xs += xs_path(t);
      n_pr += pr_path(t);
      n_wb += wb_path(t);
      n_wr += wr_path(t);
    }
  }
  std::printf("\n%d passed, %d failed  (%llu cycles simulated; %d jobs on the x stream, %d with paired "
              "int16 weights, %d with blocked weights, %d with int16 weights rounded on load)\n", pass, fail,
              (unsigned long long)g_cycle, n_xs, n_pr, n_wb, n_wr);
#if VM_TRACE
  if (tb.tfp) tb.tfp->close();
#endif
  tb.top->final();
  return fail ? 1 : 0;
}
