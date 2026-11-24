// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// tb_main.cpp — Verilator testbench for MatmulKernel8, the 8-bit MatmulKernel
// (doc/plans/INT8_PLAN.md §10.1).
//
// Runs matrix products through the real AXI interfaces against sparse-memory
// slave models with randomised timing and checks, per case:
//   * every C element bit-exactly against the C++ oracle (m8_ref.h), which reads
//     A, the δ plane, B and the column parameters straight from the DDR image
//     through the kernel's layouts (row-major, tile-major packed, GEMV image);
//   * on fixtures (scripts/gen_fixtures.py, from inference-scheduler/src/int8_spec.py),
//     the oracle against the specification's C;
//   * that no byte outside the C elements was written;
//   * the AXI protocol on all ports, ap_done / interrupt behaviour.
//
// Usage:
//   Vtb [--fixtures DIR] [--random N] [--seed S] [--timing fast|rand|slow]
//       [--case "n k m batch packed kw fmt [mode]"] [--perf] [--quiet]
//       [--max-cycles N] [--trace FILE]
// ---------------------------------------------------------------------------
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>

#include "VMatmulKernel8.h"
#include "axi_models.h"
#include "m8_ref.h"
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

// Register map (rtl/m8_ctrl_s_axi.sv)
enum : uint8_t {
  R_CTRL = 0x00, R_GIE = 0x04, R_IER = 0x08, R_ISR = 0x0C,
  R_A = 0x10, R_B = 0x1C, R_C = 0x28, R_N = 0x34, R_K = 0x3C, R_M = 0x44,
  R_BATCH = 0x4C, R_AS = 0x54, R_BS = 0x5C, R_CS = 0x64, R_BP = 0x6C, R_KW = 0x74,
  R_D = 0x7C, R_DS = 0x88, R_P = 0x90, R_PS = 0x9C, R_FMT = 0xA4,
};

// ---------------------------------------------------------------------------
// Test case description
// ---------------------------------------------------------------------------
struct Case : M8Job {
  std::string label;
  // Explicit data (fixtures): the regions' bytes; empty -> random fill.
  std::vector<uint8_t> av, dv, bv, pv, cv;
  int data_mode = 0;                      // 0 small, 1 full range, 2 mixed
};

static uint64_t a_bytes(const Case& t) {
  const uint64_t slices = t.batch ? t.batch - 1 : 0;
  return ((t.as ? slices * t.as : 0) + (uint64_t)t.n * t.k) * m8_ab(t);
}
static uint64_t d_bytes(const Case& t) {
  if (m8_afmt(t) != 1) return 0;
  const uint64_t slices = t.batch ? t.batch - 1 : 0;
  return (t.ds ? slices * t.ds : 0) + (uint64_t)t.n * (t.k / 32);
}
static uint64_t b_bytes(const Case& t) {
  const uint64_t slices = t.batch ? t.batch - 1 : 0;
  return (t.bs ? slices * t.bs : 0) + m8_b_slice_bytes(t);
}
static uint64_t p_bytes(const Case& t) {
  const uint64_t slices = t.batch ? t.batch - 1 : 0;
  return 8 * ((t.ps ? slices * t.ps : 0) + (uint64_t)t.m);
}
static uint64_t c_bytes(const Case& t) {
  const uint64_t slices = t.batch ? t.batch - 1 : 0;
  return (slices * t.cs + (uint64_t)t.n * t.m) * m8_cb(t);
}

// ---------------------------------------------------------------------------
// Simulation harness
// ---------------------------------------------------------------------------
struct Tb {
  std::unique_ptr<VerilatedContext> ctx;
  std::unique_ptr<VMatmulKernel8>   top;
  Memory        mem;
  Timing        tim;
  std::mt19937  rng{1};
  AxiReadSlave  rd0{}, rd1{};
  AxiWriteSlave wr{};
  AxiLiteMaster lite{};
  uint64_t      max_cycles = 50'000'000;
  bool          quiet = false;
  bool          in_reset = false;    // AXI slaves ignore the bus during reset
#if VM_TRACE
  std::unique_ptr<TraceT> tfp;
#endif

  Tb(int argc, char** argv) {
    ctx.reset(new VerilatedContext);
    ctx->commandArgs(argc, argv);    // +verilator+rand+reset+2 +verilator+seed+N
    top.reset(new VMatmulKernel8{ctx.get()});
    auto* T = top.get();
    rd0 = {"gmem0", &T->m_axi_gmem0_ARVALID, &T->m_axi_gmem0_ARREADY, &T->m_axi_gmem0_ARLEN,
           &T->m_axi_gmem0_ARSIZE, &T->m_axi_gmem0_ARBURST, &T->m_axi_gmem0_ARID,
           &T->m_axi_gmem0_ARADDR, &T->m_axi_gmem0_RVALID, &T->m_axi_gmem0_RREADY,
           &T->m_axi_gmem0_RLAST, &T->m_axi_gmem0_RRESP, &T->m_axi_gmem0_RID,
           &T->m_axi_gmem0_RDATA, &mem, &tim, &rng};
    rd1 = {"gmem1", &T->m_axi_gmem1_ARVALID, &T->m_axi_gmem1_ARREADY, &T->m_axi_gmem1_ARLEN,
           &T->m_axi_gmem1_ARSIZE, &T->m_axi_gmem1_ARBURST, &T->m_axi_gmem1_ARID,
           &T->m_axi_gmem1_ARADDR, &T->m_axi_gmem1_RVALID, &T->m_axi_gmem1_RREADY,
           &T->m_axi_gmem1_RLAST, &T->m_axi_gmem1_RRESP, &T->m_axi_gmem1_RID,
           &T->m_axi_gmem1_RDATA, &mem, &tim, &rng};
    wr = {"gmem2", &T->m_axi_gmem2_AWVALID, &T->m_axi_gmem2_AWREADY, &T->m_axi_gmem2_AWLEN,
          &T->m_axi_gmem2_AWSIZE, &T->m_axi_gmem2_AWBURST, &T->m_axi_gmem2_AWADDR,
          &T->m_axi_gmem2_WVALID, &T->m_axi_gmem2_WREADY, &T->m_axi_gmem2_WLAST,
          &T->m_axi_gmem2_WSTRB, &T->m_axi_gmem2_WDATA, &T->m_axi_gmem2_BVALID,
          &T->m_axi_gmem2_BREADY, &T->m_axi_gmem2_BRESP, &T->m_axi_gmem2_BID,
          &mem, &tim, &rng};
    // the outstanding bursts the IP declares (m8_pkg RD_OUTS / WR_OUTS, package_ip.tcl)
    rd0.outs_limit = rd1.outs_limit = 16;  wr.outs_limit = 16;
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

    // Unused inputs of the read-only / write-only ports.
    T->m_axi_gmem0_AWREADY = 0; T->m_axi_gmem0_WREADY = 0; T->m_axi_gmem0_BVALID = 0;
    T->m_axi_gmem1_AWREADY = 0; T->m_axi_gmem1_WREADY = 0; T->m_axi_gmem1_BVALID = 0;
    T->m_axi_gmem2_ARREADY = 0; T->m_axi_gmem2_RVALID = 0;
  }

  void tick() {
    auto* T = top.get();
    rd0.drive(); rd1.drive(); wr.drive();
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
    rd0.sample(); rd1.sample(); wr.sample(); lite.sample();
    if (T->m_axi_gmem0_AWVALID || T->m_axi_gmem0_WVALID || T->m_axi_gmem1_AWVALID ||
        T->m_axi_gmem1_WVALID || T->m_axi_gmem2_ARVALID)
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
    if (T->m_axi_gmem0_ARVALID || T->m_axi_gmem1_ARVALID || T->m_axi_gmem2_AWVALID ||
        T->m_axi_gmem2_WVALID || T->s_axi_ctrl_BVALID || T->s_axi_ctrl_RVALID || T->__SYM__interrupt)
      tb_fatal("AXI VALID or interrupt still high after reset");
    top->ap_rst_n = 1;
    for (int i = 0; i < 4; i++) tick();
  }

  void wr64(uint8_t reg, uint64_t v) {
    lite.write(reg, (uint32_t)v);
    lite.write(reg + 4, (uint32_t)(v >> 32));
  }

  // Random fill of the regions a case reads.
  void fill(Case& t) {
    auto U = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const int af = m8_afmt(t);
    auto rnd_a = [&]() -> int {
      const int mode = t.data_mode == 2 ? (U(0, 3) == 0 ? 1 : 0) : t.data_mode;
      if (af == 2) return mode ? U(-32768, 32767) : U(-512, 512);
      return mode ? U(-128, 127) : U(-24, 24);
    };
    const uint64_t na = a_bytes(t) / m8_ab(t);
    for (uint64_t i = 0; i < na; i++) {
      if (af == 2) mem.wr16(t.a + 2 * i, (uint16_t)(int16_t)rnd_a());
      else         mem.wr8(t.a + i, (uint8_t)(int8_t)rnd_a());
    }
    for (uint64_t i = 0; i < d_bytes(t); i++) mem.wr8(t.d + i, (uint8_t)U(0, 7));
    const uint64_t nb = b_bytes(t);
    for (uint64_t i = 0; i < nb; i++)
      mem.wr8(t.b + i, (uint8_t)(int8_t)(t.data_mode == 1 ? U(-128, 127) : U(-127, 127)));
    if (t.kw == 0 && t.packed) {        // the column padding of every tile is zero
      const uint32_t slices = t.bs ? t.batch : 1;
      for (uint32_t s = 0; s < slices; s++)
        for (uint32_t kk = 0; kk < t.k; kk++)
          for (uint32_t p = t.m; p < m8_packed_m(t.m); p++)
            mem.wr8(t.b + (uint64_t)s * t.bs + m8_b_index(t, kk, p), 0);
    }
    // column parameters: a shift that puts C around its range (some saturated,
    // some rounded), a bias that is 0, small or anything
    const double xmag = af == 2 ? (t.data_mode ? 18000.0 : 300.0)
                                : (t.data_mode ? 70.0 : 14.0) * (af == 1 ? 16.0 : 128.0);
    const double amag = std::sqrt((double)std::max<uint32_t>(t.k, 1)) * xmag * 73.0;
    const int cbits = m8_c16(t) ? 15 : 7;
    const int s0 = std::max(0, (int)std::lround(std::log2(std::max(1.0, amag))) - cbits);
    const uint64_t np = p_bytes(t) / 8;
    const int bmode = U(0, 2);
    for (uint64_t i = 0; i < np; i++) {
      const uint64_t r = t.p + 8 * i;
      int32_t bias = 0;
      if (bmode == 1) bias = U(-(1 << 20), 1 << 20);
      if (bmode == 2) bias = (int32_t)rng();
      int s = s0 + U(-3, 3);
      if (U(0, 40) == 0) s = U(0, 39);
      s = std::min(39, std::max(0, s));
      for (int j = 0; j < 4; j++) mem.wr8(r + j, (uint8_t)(bias >> (8 * j)));
      mem.wr8(r + 4, (uint8_t)s);
      for (int j = 5; j < 8; j++) mem.wr8(r + j, 0);
    }
  }

  // Runs one case; returns the kernel cycle count (0 on failure).
  uint64_t run(Case& t) {
    // ---- place data --------------------------------------------------------------
    if (t.cv.size()) {
      for (size_t i = 0; i < t.av.size(); i++) mem.wr8(t.a + i, t.av[i]);
      for (size_t i = 0; i < t.dv.size(); i++) mem.wr8(t.d + i, t.dv[i]);
      for (size_t i = 0; i < t.bv.size(); i++) mem.wr8(t.b + i, t.bv[i]);
      for (size_t i = 0; i < t.pv.size(); i++) mem.wr8(t.p + i, t.pv[i]);
    } else {
      fill(t);
    }

    std::vector<int32_t> ref;
    m8_reference(mem, t, ref);
    const uint32_t cb = m8_cb(t);
    if (t.cv.size()) {
      if (t.cv.size() != ref.size() * cb)
        tb_fatal("%s: c.hex has %zu bytes, expected %zu", t.label.c_str(), t.cv.size(), ref.size() * cb);
      for (size_t i = 0; i < ref.size(); i++) {
        const int32_t f = cb == 2 ? (int16_t)(t.cv[2 * i] | (t.cv[2 * i + 1] << 8)) : (int8_t)t.cv[i];
        if (f != ref[i])
          tb_fatal("%s: the oracle disagrees with the specification at %zu (%d vs %d)",
                   t.label.c_str(), i, ref[i], f);
      }
    }

    // ---- run ------------------------------------------------------------------------------
    mem.written.clear();
    wr64(R_A, t.a); wr64(R_B, t.b); wr64(R_C, t.c); wr64(R_D, t.d); wr64(R_P, t.p);
    lite.write(R_N, t.n); lite.write(R_K, t.k); lite.write(R_M, t.m);
    lite.write(R_BATCH, t.batch);
    lite.write(R_AS, t.as); lite.write(R_BS, t.bs); lite.write(R_CS, t.cs);
    lite.write(R_DS, t.ds); lite.write(R_PS, t.ps);
    lite.write(R_BP, t.packed); lite.write(R_KW, t.kw); lite.write(R_FMT, t.fmt);
    lite.write(R_GIE, 1); lite.write(R_IER, 1);

    if (lite.read(R_K) != t.k || lite.read(R_A) != (uint32_t)t.a || lite.read(R_FMT) != t.fmt ||
        lite.read(R_P) != (uint32_t)t.p || lite.read(R_DS) != t.ds)
      tb_fatal("register read-back mismatch");
    if (!(lite.read(R_CTRL) & 4)) tb_fatal("kernel not idle before start");

    lite.write(R_CTRL, 1);
    const uint64_t t0 = g_cycle;
    uint64_t done_at = 0;
    while (!top->__SYM__interrupt) {
      tick();
      if (g_cycle - t0 > max_cycles) {
        std::fprintf(stderr, "TIMEOUT %s after %llu cycles\n", t.label.c_str(),
                     (unsigned long long)(g_cycle - t0));
        return 0;
      }
    }
    done_at = g_cycle;
    const uint32_t ctrl = lite.read(R_CTRL);
    if (!(ctrl & 2)) tb_fatal("interrupt without ap_done (ctrl %x)", ctrl);
    if (!(ctrl & 4)) tb_fatal("not idle after done (ctrl %x)", ctrl);
    if (lite.read(R_CTRL) & 2) tb_fatal("ap_done not cleared on read");
    if (!(lite.read(R_ISR) & 1)) tb_fatal("ISR done bit not set");
    lite.write(R_ISR, 1);
    for (int i = 0; i < 4; i++) tick();
    if (top->__SYM__interrupt) tb_fatal("interrupt still asserted after ISR clear");
    if (!rd0.idle() || !rd1.idle() || !wr.idle())
      tb_fatal("AXI traffic outstanding after ap_done");

    // ---- check --------------------------------------------------------------------------
    size_t bad = 0;
    for (uint32_t bi = 0; bi < t.batch; bi++)
      for (uint32_t r = 0; r < t.n; r++)
        for (uint32_t p = 0; p < t.m; p++) {
          const uint64_t addr = t.c + cb * ((uint64_t)bi * t.cs + (uint64_t)r * t.m + p);
          const int32_t got = cb == 2 ? (int16_t)mem.rd16(addr) : (int8_t)mem.rd8(addr);
          const int32_t exp = ref[((size_t)bi * t.n + r) * t.m + p];
          bool wrote = mem.was_written(addr) && (cb == 1 || mem.was_written(addr + 1));
          if (got != exp || !wrote) {
            if (bad < 5)
              std::fprintf(stderr, "  MISMATCH %s bi=%u r=%u p=%u got=%d exp=%d%s\n",
                           t.label.c_str(), bi, r, p, got, exp, wrote ? "" : " (not written)");
            bad++;
          }
          for (uint32_t j = 0; j < cb; j++) mem.unmark(addr + j);   // accounted for
        }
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
      std::printf("FAIL  %-44s  %zu/%zu wrong, %zu stray bytes\n", t.label.c_str(), bad,
                  ref.size(), stray);
      return 0;
    }
    if (!quiet) {
      const double macs = (double)t.batch * t.n * t.k * t.m;
      static const char* af_name[] = {"i8", "i8b", "i16"};
      std::printf("PASS  %-44s  n=%u k=%u m=%u b=%u %s %s>%s  %llu cyc  %.1f MAC/cyc\n",
                  t.label.c_str(), t.n, t.k, t.m, t.batch,
                  t.kw ? ("kw" + std::to_string(t.kw)).c_str() : (t.packed ? "pk" : "rm"),
                  af_name[m8_afmt(t)], m8_c16(t) ? "i16" : "i8",
                  (unsigned long long)cyc, macs / (double)cyc);
    }
    return cyc;
  }
};

// ---------------------------------------------------------------------------
// Case construction
// ---------------------------------------------------------------------------
static uint64_t g_region = 0x0000'0008'0000'0000ull;   // above 4 GiB

// misalign: shift the C base (and, beyond the kernel contract, the A / B /
// δ / P bases) by a random number of bytes within the first 16-byte word.
static void place(Case& t, std::mt19937& rng, bool misalign) {
  auto next = [&](uint64_t bytes) {
    uint64_t base = g_region;
    g_region += (bytes + 0x10000) & ~0xFFFull;
    g_region += 0x1000 * (rng() % 4) + 16 * (rng() % 256);
    g_region &= ~15ull;
    return base;
  };
  auto skew = [&](uint32_t al) { return misalign ? al * (rng() % (16 / al)) : 0; };
  const uint32_t ab = m8_ab(t), cb = m8_cb(t);
  t.a = next(std::max<uint64_t>(a_bytes(t), t.av.size()) + 64) + ((rng() & 3) == 0 ? skew(ab) : 0);
  t.d = next(std::max<uint64_t>(d_bytes(t), t.dv.size()) + 64) + ((rng() & 3) == 0 ? skew(1) : 0);
  t.b = next(std::max<uint64_t>(b_bytes(t), t.bv.size()) + 64) + ((rng() & 3) == 0 ? skew(1) : 0);
  t.p = next(std::max<uint64_t>(p_bytes(t), t.pv.size()) + 64) + ((rng() & 3) == 0 ? skew(1) : 0);
  t.c = next(c_bytes(t) + 64) + skew(cb);
}

static Case make_case(uint32_t n, uint32_t k, uint32_t m, uint32_t batch, uint32_t packed,
                      uint32_t kw, uint32_t fmt, std::mt19937& rng, int broadcast = 0,
                      bool pad = false) {
  Case t;
  t.n = n; t.k = k; t.m = m; t.batch = batch; t.packed = packed; t.kw = kw; t.fmt = fmt;
  auto padded = [&](uint64_t v) { return (uint32_t)(v + (pad ? rng() % 40 : 0)); };
  t.as = (broadcast & 1) ? 0 : padded((uint64_t)n * k);
  t.ds = (broadcast & 1) ? 0 : padded((uint64_t)n * (k / 32));
  t.bs = (broadcast & 2) ? 0 : padded(m8_b_slice_bytes(t));
  t.ps = (broadcast & 4) ? 0 : padded(m);
  t.cs = (uint32_t)((uint64_t)n * m + (pad ? rng() % 24 : 0));
  t.data_mode = (int)(rng() % 3);
  return t;
}

// A random case that satisfies the kernel's documented constraints.
static Case random_case(std::mt19937& rng) {
  auto U = [&](uint32_t lo, uint32_t hi) {
    return std::uniform_int_distribution<uint32_t>(lo, hi)(rng);
  };
  const uint32_t mode = U(0, 5);   // 0,1 row-major  2 packed  3..5 GEMV
  const uint32_t af = U(0, 2), c16 = U(0, 1);
  uint32_t n = (U(0, 3) == 0) ? U(1, 3) : U(1, 13);
  uint32_t batch = (U(0, 3) == 0) ? U(2, 3) : 1;
  int bc = (batch > 1) ? (int)U(0, 7) : 0;
  const uint32_t kq0 = (af == 1) ? 32 : 1;
  Case t;
  if (mode <= 2) {
    uint32_t k = (U(0, 5) == 0) ? U(1, 40) : U(1, 700);
    uint32_t m = (U(0, 5) == 0) ? U(1, 40) : U(1, 2200);
    if (U(0, 30) == 0) k = 4096 - U(0, 40);
    k = std::max(kq0, k / kq0 * kq0);
    t = make_case(n, k, m, batch, mode == 2, 0, af | (c16 << 2), rng, bc, U(0, 1));
  } else {
    const uint32_t kw = 1u << U(0, 3);
    const uint32_t kq = std::max<uint32_t>(kq0, (kw == 1) ? 16 : 16 * kw);
    uint32_t k = kq * U(1, std::max(1u, 1200 / kq));
    if (U(0, 30) == 0) k = 4096 / kq * kq;
    uint32_t m = (U(0, 4) == 0) ? U(1, 300) : 16 * U(1, 150);
    t = make_case(n, k, m, batch, U(0, 1), kw, af | (c16 << 2), rng, bc, U(0, 1));
  }
  char buf[128];
  std::snprintf(buf, sizeof buf, "rand_n%u_k%u_m%u_b%u_%s%u_f%u", t.n, t.k, t.m, t.batch,
                t.kw ? "kw" : (t.packed ? "pk" : "rm"), t.kw, t.fmt);
  t.label = buf;
  return t;
}

// ---------------------------------------------------------------------------
// Fixtures: manifest.txt + test_NN_{a,d,b,p,c}.hex (scripts/gen_fixtures.py):
// 16 bytes a line as 32 hex digits, byte 0 first; the last line of a region
// may be short.  Manifest: idx n k m batch as bs cs ds ps packed kw fmt nc label
// (nc: the C region's bytes).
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
    if (tok.size() < 15) tb_fatal("bad manifest line: %s", line.c_str());
    Case t;
    const int idx = std::stoi(tok[0]);
    t.n = std::stoul(tok[1]); t.k = std::stoul(tok[2]); t.m = std::stoul(tok[3]);
    t.batch = std::stoul(tok[4]); t.as = std::stoul(tok[5]); t.bs = std::stoul(tok[6]);
    t.cs = std::stoul(tok[7]); t.ds = std::stoul(tok[8]); t.ps = std::stoul(tok[9]);
    t.packed = std::stoul(tok[10]); t.kw = std::stoul(tok[11]); t.fmt = std::stoul(tok[12]);
    t.label = "fx" + tok[0] + "_" + tok[14];
    if (t.label.size() > 44) t.label.resize(44);
    char pre[32];
    std::snprintf(pre, sizeof pre, "/test_%02d_", idx);
    t.av = read_hex(dir + pre + "a.hex");
    if (m8_afmt(t) == 1) t.dv = read_hex(dir + pre + "d.hex");
    t.bv = read_hex(dir + pre + "b.hex");
    t.pv = read_hex(dir + pre + "p.hex");
    t.cv = read_hex(dir + pre + "c.hex");
    t.cv.resize(std::stoul(tok[13]));
    out.push_back(std::move(t));
  }
  return out;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  std::string fixtures, trace, one_case, timing = "rand";
  int n_random = 0;
  unsigned seed = 1;
  bool perf = false, quiet = false;
  uint64_t max_cycles = 50'000'000;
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
    else if (a == "--max-cycles") max_cycles = std::stoull(next());
    else if (a == "--trace") trace = next();
    else if (a.rfind("+verilator", 0) == 0) {}
    else tb_fatal("unknown argument %s", a.c_str());
  }

  Tb tb(argc, argv);
  tb.rng.seed(seed);
  tb.max_cycles = max_cycles;
  tb.quiet = quiet;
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
  if (!one_case.empty()) {
    std::istringstream is(one_case);
    uint32_t n, k, m, batch, packed, kw, fmt;
    is >> n >> k >> m >> batch >> packed >> kw >> fmt;
    Case t = make_case(n, k, m, batch, packed, kw, fmt, crng);
    if (!(is >> t.data_mode)) t.data_mode = 0;
    t.label = "case";
    cases.push_back(t);
  }
  if (perf) {
    auto add = [&](const char* l, uint32_t n, uint32_t k, uint32_t m, uint32_t pk, uint32_t kw,
                   uint32_t fmt) {
      Case t = make_case(n, k, m, 1, pk, kw, fmt, crng);
      t.label = l;
      cases.push_back(t);
    };
    add("perf_gemv_576x1536_kw1_i8b", 1, 576, 1536, 0, 1, 1 | 4);
    add("perf_gemv_960x2560_kw4_i8b", 1, 960, 2560, 0, 4, 1 | 4);   // SmolLM2-360M's up / gate
    add("perf_gemv_512x1536_kw8_i8b", 1, 512, 1536, 0, 8, 1 | 4);
    add("perf_gemv_1536x576_kw4_i8b", 1, 1536, 576, 0, 4, 1 | 4);
    add("perf_gemv_576x1536_kw4_i8b", 1, 576, 1536, 0, 4, 1 | 4);   // 9 K blocks: the last is split
    add("perf_gemv_960x4096_kw1_i16", 1, 960, 4096, 0, 1, 2 | 4);   // a W8A16 LM-head slice
    add("perf_gemv4_576x1536_kw1_i8b", 4, 576, 1536, 0, 1, 1 | 4);
    add("perf_fc_1x4096x512_rm_i8", 1, 4096, 512, 0, 0, 0);
    add("perf_gemm_64x576x576_pk_i8b", 64, 576, 576, 1, 0, 1);
    add("perf_gemm_64x576x576_rm_i8b", 64, 576, 576, 0, 0, 1);
    add("perf_gemm_128x256x2048_pk_i8", 128, 256, 2048, 1, 0, 0);
    add("perf_gemm_256x64x64_rm_i8b", 256, 64, 64, 0, 0, 1 | 4);
    add("perf_gemm_64x144x576_pk_i8", 64, 144, 576, 1, 0, 0);       // 9 K blocks: the last is split
  }
  for (int i = 0; i < n_random; i++) cases.push_back(random_case(crng));
  if (cases.empty()) tb_fatal("nothing to run (use --fixtures, --random, --case or --perf)");

  int pass = 0, fail = 0;
  for (auto& t : cases) {
    set_timing(perf ? "fast" : timing);
    if (t.label.rfind("fx", 0) == 0 || t.label == "case" || perf)
      place(t, crng, false);
    else
      place(t, crng, (crng() & 1) != 0);
    tb.mem.clear();
    if (tb.run(t)) pass++;
    else fail++;
  }
  std::printf("\n%d passed, %d failed  (%llu cycles simulated)\n", pass, fail,
              (unsigned long long)g_cycle);
#if VM_TRACE
  if (tb.tfp) tb.tfp->close();
#endif
  tb.top->final();
  return fail ? 1 : 0;
}
