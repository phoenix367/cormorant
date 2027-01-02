// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// tb_main.cpp — Verilator testbench of the BCU-1525's command sequencer
// (hw/bcu1525/rtl/bcu_seq.sv; doc/plans/BCU1525_SEQ_PLAN.md phase S0).
//
// tb_seq puts five tb_kernel stubs (the kernels' control slave, a counter as
// the core) on the sequencer's lanes: all five built (the int16 set) or lane 1
// unbuilt (the 8-bit set: no MatmulKernel), TB_LANES / tb_seq's LANES.
// Here: the card memory (program reads, trace writes; random latencies and
// READY / VALID timing, protocol checks), the control block, the host's path
// to the kernels (random traffic while programs run), random programs and
// the reference they are checked against:
//   - each job's 124 argument words at its Start equal the program's
//     REGS / REGSO writes so far (and the host's, between programs);
//   - no argument write or Start reaches a kernel with a job pending;
//   - jobs start in program order, after every job a WAIT / WAITALL before
//     them waited for and after the RESUME of every YIELD before them, and
//     before the YIELDs after them; every job is done before DONE;
//   - the trace: BEGIN, then START / YIELD / RESUME / MARK / END in program
//     order, one DONE per job with the job's length, padding only at flushes;
//   - the counters, the host's rejected writes, kirq_host = the kernels'
//     lines of the lanes not owned;
// then directed tests: every error code, ABORT, takeover of a busy kernel and
// of one with ISR bits left set, the trace ring wrapping and the trace off,
// and the cost of a call (cycles per register word).
//
//   Vtb [--seed N] [--programs N] [--quiet]
// ---------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "Vtb_seq.h"
#include "verilated.h"

#ifndef TB_LANES
#define TB_LANES 0x1D
#endif

static constexpr int      NL       = 5;
static constexpr uint32_t LANES    = TB_LANES;
static constexpr int      REGS_MAX = 124;

uint64_t g_cycle = 0;
static std::mt19937_64 rng(1);
static bool quiet = false;

[[noreturn]] static void fatal(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "FAIL @%llu: ", (unsigned long long)g_cycle);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  va_end(ap);
  exit(1);
}
#define CHECK(c, ...) do { if (!(c)) fatal(__VA_ARGS__); } while (0)

static uint64_t urand(uint64_t lo, uint64_t hi) { return std::uniform_int_distribution<uint64_t>(lo, hi)(rng); }
static bool coin(double p) { return std::uniform_real_distribution<double>(0, 1)(rng) < p; }
static bool built(int l) { return l >= 0 && l < NL && ((LANES >> l) & 1); }

// ---------------------------------------------------------------------------
// The kernel stubs (DPI)
// ---------------------------------------------------------------------------
struct Job { uint64_t start = 0, done = 0; std::vector<uint32_t> regs; };
struct Kern {
  std::vector<Job>      jobs;
  std::vector<uint32_t> cur = std::vector<uint32_t>(REGS_MAX);
  std::deque<int>       lat_q;              // lengths of the next jobs
  int lat_lo = 0, lat_hi = 30;
  double p_long = 0.05;
  int long_lo = 100, long_hi = 1500;
  std::set<uint32_t>    scratch;            // host writes the kernel saw
  int werr_addr = -1, rerr_addr = -1;       // one SLVERR on this access, then disarmed
  bool spur = false;                        // one ap_done with no job
  bool busy() const { return !jobs.empty() && jobs.back().done == 0; }
};
static Kern K[NL];

extern "C" int tb_klat(int lane) {
  Kern& k = K[lane];
  if (!k.lat_q.empty()) { int v = k.lat_q.front(); k.lat_q.pop_front(); return v; }
  if (coin(k.p_long)) return (int)urand(k.long_lo, k.long_hi);
  return (int)urand(k.lat_lo, k.lat_hi);
}
extern "C" void tb_kreg(int lane, int idx, int v) { K[lane].cur[idx] = (uint32_t)v; }
extern "C" void tb_kstart(int lane) {
  Job j;
  j.start = g_cycle;
  j.regs  = K[lane].cur;
  K[lane].jobs.push_back(std::move(j));
}
extern "C" void tb_kdone(int lane) {
  CHECK(K[lane].busy(), "lane %d: done without a job", lane);
  K[lane].jobs.back().done = g_cycle;
}
extern "C" void tb_kviol(int lane, int code, int addr) {
  fatal("lane %d: %s (0x%x) reached the kernel while a job was pending", lane,
        code == 1 ? "an argument write" : "a Start", addr);
}
extern "C" void tb_kscratch(int lane, int v) { K[lane].scratch.insert((uint32_t)v); }
extern "C" int tb_kerr(int lane, int is_read, int addr) {
  int& a = is_read ? K[lane].rerr_addr : K[lane].werr_addr;
  if (a != addr) return 0;
  a = -1;
  return 1;
}


// ---------------------------------------------------------------------------
// Card memory
// ---------------------------------------------------------------------------
struct Mem {
  std::unordered_map<uint64_t, std::array<uint32_t, 4>> b;   // 16-byte beats by addr >> 4
  uint64_t err_lo = 0, err_hi = 0;                           // reads here answer SLVERR

  static std::array<uint32_t, 4> junk(uint64_t a) {
    std::array<uint32_t, 4> v;
    for (int i = 0; i < 4; i++) v[i] = (uint32_t)(((a + 4 * i) * 0x9E3779B97F4A7C15ull) >> 29);
    return v;
  }
  std::array<uint32_t, 4> rd(uint64_t a) const {
    auto it = b.find(a >> 4);
    return it != b.end() ? it->second : junk(a & ~15ull);
  }
  void wr32(uint64_t a, uint32_t v) {
    auto it = b.find(a >> 4);
    if (it == b.end()) it = b.emplace(a >> 4, junk(a & ~15ull)).first;
    it->second[(a >> 2) & 3] = v;
  }
  uint32_t rd32(uint64_t a) const { return rd(a)[(a >> 2) & 3]; }
  uint64_t rd64(uint64_t a) const { return rd32(a) | (uint64_t)rd32(a + 4) << 32; }
};

struct RdPort {     // program fetch
  Vtb_seq* T; Mem* mem;
  struct Req { uint64_t addr; int beats; uint64_t at; };
  std::deque<Req> q;
  int beat = 0;
  bool rv = false, ar_pend = false;
  uint64_t ar_addr = 0; int ar_len = 0;
  double p_ar = 0.7, p_r = 0.8;
  int lat_lo = 8, lat_hi = 60;
  uint64_t bursts = 0, beats = 0;

  void drive() {
    T->m_arready = coin(p_ar);
    if (!rv && !q.empty() && q.front().at <= g_cycle && coin(p_r)) rv = true;
    T->m_rvalid = rv;
    T->m_rresp  = 0;
    if (rv) {
      uint64_t a = q.front().addr + 16ull * beat;
      auto v = mem->rd(a);
      for (int i = 0; i < 4; i++) T->m_rdata[i] = v[i];
      if (a >= mem->err_lo && a < mem->err_hi) T->m_rresp = 2;
    }
  }
  void sample() {
    if (ar_pend) {
      CHECK(T->m_arvalid, "ARVALID dropped before ARREADY");
      CHECK(T->m_araddr == ar_addr && T->m_arlen == ar_len, "AR changed while waiting");
    }
    ar_pend = false;
    if (T->m_arvalid && T->m_arready) {
      uint64_t a = T->m_araddr;
      int n = T->m_arlen + 1;
      CHECK((a & 15) == 0, "unaligned ARADDR %llx", (unsigned long long)a);
      CHECK(n <= 16, "ARLEN %d", n - 1);
      CHECK((a >> 8) == ((a + 16ull * n - 1) >> 8), "read burst crosses 256 bytes: %llx + %d", (unsigned long long)a, n);
      q.push_back({a, n, g_cycle + urand(lat_lo, lat_hi)});
      bursts++;
    } else if (T->m_arvalid) {
      ar_pend = true; ar_addr = T->m_araddr; ar_len = T->m_arlen;
    }
    if (rv && T->m_rready) {
      beats++;
      rv = false;
      if (++beat == q.front().beats) { beat = 0; q.pop_front(); }
    }
  }
};

struct WrPort {     // trace
  Vtb_seq* T; Mem* mem;
  std::deque<uint64_t> aw;
  std::deque<std::pair<std::array<uint32_t, 4>, bool>> w;
  std::deque<uint64_t> b_at;
  bool bv = false, aw_pend = false;
  uint64_t aw_addr = 0;
  double p_aw = 0.7, p_w = 0.7, p_b = 0.8;
  int b_lo = 2, b_hi = 40;
  int b_err = 0;            // > 0: answer this many lines with SLVERR
  bool b_err_now = false;
  uint64_t lines = 0;

  void drive() {
    T->m_awready = coin(p_aw);
    T->m_wready  = coin(p_w);
    if (!bv && !b_at.empty() && b_at.front() <= g_cycle && coin(p_b)) {
      bv = true;
      b_err_now = b_err > 0;
      if (b_err > 0) b_err--;
    }
    T->m_bvalid = bv;
    T->m_bresp  = (bv && b_err_now) ? 2 : 0;
  }
  void sample() {
    if (aw_pend) CHECK(T->m_awvalid && T->m_awaddr == aw_addr, "AW dropped or changed while waiting");
    aw_pend = false;
    if (T->m_awvalid && T->m_awready) {
      uint64_t a = T->m_awaddr;
      CHECK((a & 63) == 0, "trace line not 64-byte aligned: %llx", (unsigned long long)a);
      CHECK(T->m_awlen == 3, "AWLEN %d", T->m_awlen);
      aw.push_back(a);
    } else if (T->m_awvalid) {
      aw_pend = true; aw_addr = T->m_awaddr;
    }
    if (T->m_wvalid && T->m_wready) {
      std::array<uint32_t, 4> v;
      for (int i = 0; i < 4; i++) v[i] = T->m_wdata[i];
      CHECK(T->m_wstrb == 0xFFFF, "WSTRB %x", T->m_wstrb);
      w.push_back({v, (bool)T->m_wlast});
    }
    while (!aw.empty() && w.size() >= 4) {
      for (int k = 0; k < 4; k++) {
        CHECK(w.front().second == (k == 3), "WLAST on beat %d", k);
        for (int i = 0; i < 4; i++) mem->wr32(aw.front() + 16 * k + 4 * i, w.front().first[i]);
        w.pop_front();
      }
      aw.pop_front();
      b_at.push_back(g_cycle + urand(b_lo, b_hi));
      lines++;
    }
    if (bv && T->m_bready) { bv = false; b_at.pop_front(); }
  }
};

// ---------------------------------------------------------------------------
// AXI4-Lite masters: the control block, and the host's path to the kernels
// ---------------------------------------------------------------------------
struct Lite {
  Vtb_seq* T;
  int op = 0;            // 0 idle, 1 write, 2 read
  bool aw_done = false, w_done = false, ar_done = false, done = false;
  uint32_t addr = 0, data = 0, rdata = 0; int resp = 0;
  void drive() {
    T->c_awvalid = op == 1 && !aw_done;
    T->c_wvalid  = op == 1 && !w_done;
    T->c_awaddr  = addr;
    T->c_wdata   = data;
    T->c_bready  = 1;
    T->c_arvalid = op == 2 && !ar_done;
    T->c_araddr  = addr;
    T->c_rready  = 1;
  }
  void sample() {
    if (op == 1) {
      if (T->c_awvalid && T->c_awready) aw_done = true;
      if (T->c_wvalid && T->c_wready) w_done = true;
      if (T->c_bvalid && T->c_bready) { resp = T->c_bresp; done = true; op = 0; }
    } else if (op == 2) {
      if (T->c_arvalid && T->c_arready) ar_done = true;
      else if (ar_done && T->c_rvalid && T->c_rready) { rdata = T->c_rdata; resp = T->c_rresp; done = true; op = 0; }
    }
  }
};

struct HostOp {
  int lane; bool wr; uint32_t addr, data;
  std::function<void(uint32_t, int)> cb;
};
struct HostPort {
  Vtb_seq* T;
  std::deque<HostOp> q;
  bool act = false, aw_done = false, w_done = false, ar_done = false;
  double p_ready = 0.6;
  void drive() {
    if (!act && !q.empty()) { act = true; aw_done = w_done = ar_done = false; }
    const HostOp* o = act ? &q.front() : nullptr;
    if (o) T->hl = o->lane;
    T->p_awvalid = o && o->wr && !aw_done;
    T->p_wvalid  = o && o->wr && !w_done;
    T->p_awaddr  = o ? o->addr : 0;
    T->p_wdata   = o ? o->data : 0;
    T->p_arvalid = o && !o->wr && !ar_done;
    T->p_araddr  = o ? o->addr : 0;
    T->p_bready  = coin(p_ready);
    T->p_rready  = coin(p_ready);
  }
  void sample() {
    if (!act) return;
    HostOp& o = q.front();
    bool fin = false; uint32_t rd = 0; int resp = 0;
    if (o.wr) {
      if (T->p_awvalid && T->p_awready) aw_done = true;
      if (T->p_wvalid && T->p_wready) w_done = true;
      if (T->p_bvalid && T->p_bready) {
        CHECK(aw_done && w_done, "host: B before AW and W");
        fin = true; resp = T->p_bresp;
      }
    } else {
      if (T->p_arvalid && T->p_arready) ar_done = true;
      else if (ar_done && T->p_rvalid && T->p_rready) { fin = true; rd = T->p_rdata; resp = T->p_rresp; }
    }
    if (fin) {
      auto cb = o.cb;
      q.pop_front();
      act = false;
      if (cb) cb(rd, resp);
    }
  }
};

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------
enum : uint32_t {
  R_ID = 0x00, R_VERSION = 0x04, R_CTRL = 0x08, R_STATE = 0x0C, R_IRQ_ST = 0x10, R_IRQ_EN = 0x14,
  R_PADDR = 0x18, R_PADDR_HI = 0x1C, R_PWORDS = 0x20, R_PC = 0x24, R_YID = 0x28, R_ERR = 0x2C,
  R_ERRI = 0x30, R_WTO = 0x34, R_LANES = 0x38, R_TADDR = 0x40, R_TADDR_HI = 0x44, R_TWORDS = 0x48,
  R_THEAD = 0x4C, R_TLOST = 0x50, R_VAR = 0x60, R_CNT = 0x80
};
enum { C_RUN, C_WAIT, C_FETCH, C_YIELD, C_CALLS, C_REGW, C_REJ };
enum { OP_NOP, OP_REGS, OP_START, OP_WAIT, OP_REGSO, OP_YIELD, OP_END, OP_WAITALL, OP_MARK, OP_CALC };
enum { EV_PAD, EV_START, EV_DONE, EV_YIELD, EV_RESUME, EV_MARK, EV_END, EV_ERROR, EV_BEGIN };
enum { E_OPCODE = 1, E_LANE, E_RANGE, E_KACCESS, E_FETCH, E_WATCHDOG, E_PASTEND, E_ABORT, E_TRACE, E_BUSY, E_IRQ };

struct Cmd { int op, lane = 0, n = 0, first = 0; std::vector<uint32_t> data; };
struct Prog {
  std::vector<Cmd> cmds;
  std::vector<uint32_t> raw;          // a raw program (directed tests) instead of cmds
  void regs(int l, std::vector<uint32_t> d) { cmds.push_back({OP_REGS, l, (int)d.size(), 0, std::move(d)}); }
  void regso(int l, int first, std::vector<uint32_t> d) { cmds.push_back({OP_REGSO, l, (int)d.size(), first, std::move(d)}); }
  // CALC: entries of four words (ctl, M | C << 16, B lo, B hi; bcu_seq.sv's header)
  void calc(int l, std::vector<uint32_t> d) { cmds.push_back({OP_CALC, l, (int)d.size() / 4, 0, std::move(d)}); }
  void start(int l) { cmds.push_back({OP_START, l}); }
  void wait(int l) { cmds.push_back({OP_WAIT, l}); }
  void waitall(int m) { cmds.push_back({OP_WAITALL, 0, m}); }
  void yield(int id) { cmds.push_back({OP_YIELD, 0, id}); }
  void mark(int id) { cmds.push_back({OP_MARK, 0, id}); }
  void nop() { cmds.push_back({OP_NOP}); }
  void end() { cmds.push_back({OP_END}); }
  std::vector<uint32_t> words() const {
    if (!raw.empty()) return raw;
    std::vector<uint32_t> w;
    for (const Cmd& c : cmds) {
      w.push_back((uint32_t)c.op | (uint32_t)c.lane << 8 | (uint32_t)c.n << 16);
      if (c.op == OP_REGSO) w.push_back((uint32_t)c.first);
      w.insert(w.end(), c.data.begin(), c.data.end());
    }
    return w;
  }
};
static uint32_t hdr(int op, int lane, int n) { return (uint32_t)op | (uint32_t)lane << 8 | (uint32_t)n << 16; }

// A CALC entry and its value (the reference of bcu_seq.sv's pipeline)
static std::vector<uint32_t> calc_entry(int r, bool w64, int var, int q, int a, uint32_t m, uint32_t c, uint64_t b) {
  return {(uint32_t)r | (uint32_t)w64 << 7 | (uint32_t)var << 8 | (uint32_t)q << 10 | (uint32_t)(uint16_t)a << 16,
          (m & 0xFFFFu) | (c & 0xFFFFu) << 16, (uint32_t)b, (uint32_t)(b >> 32)};
}
static uint64_t calc_value(const uint32_t* e, const uint32_t* vars) {
  uint32_t t = vars[(e[0] >> 8) & 3] + (uint32_t)(int32_t)(int16_t)(e[0] >> 16);
  uint32_t mk = (1u << ((e[0] >> 10) & 15)) - 1u, c = e[1] >> 16;
  t = (t + mk) & ~mk;
  if (c && t > c) t = c;
  return (uint64_t)(t & 0x3FFFFFFu) * (e[1] & 0xFFFFu) + ((uint64_t)e[3] << 32 | e[2]);
}

struct Run {
  bool done = false, error = false;
  uint32_t err = 0, erri = 0, pc = 0, head = 0, lost = 0;
  std::vector<uint64_t> yield_at, resume_at;
  std::vector<uint32_t> yield_ids;
  uint64_t start_at = 0, end_at = 0;
  size_t base[NL] = {};
  uint64_t cnt[7] = {};
};

struct Opts {
  uint64_t taddr = 0x30'0000'0000ull;   // trace ring: channel 3
  uint32_t twords = 1u << 16;
  uint32_t timeout = 0;
  uint64_t max_cycles = 20'000'000;
  bool irq = true;
  std::function<void(Run&)> during;      // called once a few hundred cycles in (directed tests)
  int during_at = 300;
  std::function<bool(Run&)> on_yield;    // true: ABORT instead of RESUME
  uint32_t vars[4] = {};                 // VAR0..VAR3 (CALC)
};

// ---------------------------------------------------------------------------
// The testbench
// ---------------------------------------------------------------------------
struct Tb {
  std::unique_ptr<VerilatedContext> ctx;
  std::unique_ptr<Vtb_seq> T;
  Mem mem; RdPort rd; WrPort wr; Lite lite; HostPort host;
  bool in_reset = true;
  std::array<std::array<uint32_t, REGS_MAX>, NL> shadow{};   // the kernels' argument words
  // background host traffic
  bool traffic = false;
  uint32_t next_val = 1;
  struct HW { int lane; uint32_t val; int resp = -1; };
  std::vector<HW> hwrites;
  uint64_t n_host_ok = 0, n_host_rej = 0, n_host_rd = 0;

  Tb(int argc, char** argv) {
    ctx.reset(new VerilatedContext);
    ctx->commandArgs(argc, argv);
    T.reset(new Vtb_seq(ctx.get()));
    rd.T = T.get(); rd.mem = &mem;
    wr.T = T.get(); wr.mem = &mem;
    lite.T = T.get(); host.T = T.get();
    T->hl = 0;
  }

  void check_irq() {
    for (int l = 0; l < NL; l++) {
      bool k = (T->irq_k >> l) & 1, own = built(l) && ((T->own_o >> l) & 1);
      CHECK((bool)((T->kirq_host >> l) & 1) == (k && !own), "kirq_host[%d] wrong (line %d, owned %d)", l, k, own);
    }
  }
  void gen_traffic() {
    if (!traffic || !host.q.empty() || !coin(0.03)) return;
    int lane = (int)urand(0, NL - 1);
    if (coin(0.5)) {
      uint32_t a = coin(0.3) ? (uint32_t)urand(0, 3) * 4 : 0x10 + 4 * (uint32_t)urand(0, REGS_MAX - 1);
      host.q.push_back({lane, false, a, 0, [this](uint32_t, int resp) {
        CHECK(resp == 0, "host read refused");
        n_host_rd++;
      }});
    } else {
      size_t i = hwrites.size();
      uint32_t v = next_val++;
      hwrites.push_back({lane, v});
      host.q.push_back({lane, true, 0x3F0, v, [this, i](uint32_t, int resp) {
        CHECK(resp == 0 || resp == 2, "host write: response %d", resp);
        hwrites[i].resp = resp;
      }});
    }
  }
  void tick() {
    if (!in_reset) gen_traffic();
    rd.drive(); wr.drive(); lite.drive(); host.drive();
    T->k_spur = 0;
    for (int l = 0; l < NL; l++)
      if (K[l].spur) { T->k_spur |= 1 << l; K[l].spur = false; }
    T->clk = 0;
    T->eval();
    if (!in_reset) {
      rd.sample(); wr.sample(); lite.sample(); host.sample();
      check_irq();
    }
    T->clk = 1;
    T->eval();
    g_cycle++;
  }
  void reset() {
    in_reset = true;
    T->rst_n = 0;
    for (int i = 0; i < 8; i++) tick();
    T->rst_n = 1;
    for (int i = 0; i < 4; i++) tick();
    in_reset = false;
  }
  void cycles(int n) { for (int i = 0; i < n; i++) tick(); }

  void cwr(uint32_t a, uint32_t v) {
    lite.op = 1; lite.addr = a; lite.data = v; lite.aw_done = lite.w_done = lite.done = false;
    for (int i = 0; !lite.done; i++) { tick(); CHECK(i < 1000, "control write %x hangs", a); }
    CHECK(lite.resp == 0, "control write %x: response %d", a, lite.resp);
  }
  uint32_t crd(uint32_t a) {
    lite.op = 2; lite.addr = a; lite.ar_done = lite.done = false;
    for (int i = 0; !lite.done; i++) { tick(); CHECK(i < 1000, "control read %x hangs", a); }
    return lite.rdata;
  }
  uint64_t crd64(uint32_t a) { uint64_t lo = crd(a); return lo | (uint64_t)crd(a + 4) << 32; }
  void host_drain() { for (int i = 0; !host.q.empty(); i++) { tick(); CHECK(i < 100000, "host traffic hangs"); } }
  int hop(int lane, bool wr_, uint32_t a, uint32_t v, uint32_t* out = nullptr) {
    bool t = traffic;
    traffic = false;
    host_drain();
    int resp = -1; uint32_t r = 0;
    host.q.push_back({lane, wr_, a, v, [&](uint32_t d, int rs) { resp = rs; r = d; }});
    host_drain();
    traffic = t;
    if (out) *out = r;
    return resp;
  }
  void resync() {           // after a failed program: what reached the kernels
    for (int l = 0; l < NL; l++)
      if (built(l))
        for (int i = 0; i < REGS_MAX; i++) hop(l, false, 0x10 + 4 * i, 0, &shadow[l][i]);
  }
  void kernel_idle(int lane) {   // until a job the host or an error left running is done
    for (int i = 0; K[lane].busy(); i++) { tick(); CHECK(i < 10'000'000, "lane %d never finishes", lane); }
    cycles(8);
  }

  Run run(const Prog& p, uint64_t addr, const Opts& o = Opts()) {
    Run r;
    auto w = p.words();
    for (size_t i = 0; i < w.size(); i++) mem.wr32(addr + 4 * i, w[i]);
    cwr(R_PADDR, (uint32_t)addr); cwr(R_PADDR_HI, (uint32_t)(addr >> 32));
    cwr(R_PWORDS, (uint32_t)w.size());
    cwr(R_TADDR, (uint32_t)o.taddr); cwr(R_TADDR_HI, (uint32_t)(o.taddr >> 32));
    cwr(R_TWORDS, o.twords);
    cwr(R_WTO, o.timeout);
    for (int v = 0; v < 4; v++) cwr(R_VAR + 4 * v, o.vars[v]);
    cwr(R_IRQ_EN, o.irq ? 7 : 0);
    cwr(R_IRQ_ST, 7);
    for (int l = 0; l < NL; l++) r.base[l] = K[l].jobs.size();
    r.start_at = g_cycle;
    cwr(R_CTRL, 1);
    uint64_t limit = g_cycle + o.max_cycles;
    bool during_done = !o.during;
    uint64_t during_at = g_cycle + o.during_at;
    for (;;) {
      if (o.irq) {
        while (!T->irq_host) {
          tick();
          CHECK(g_cycle < limit, "the program did not finish");
          if (!during_done && g_cycle >= during_at) { during_done = true; o.during(r); }
        }
      } else {
        while ((crd(R_STATE) & 7) == 1) CHECK(g_cycle < limit, "the program did not finish");
        CHECK(!T->irq_host, "irq_host with IRQ_ENABLE = 0");
      }
      uint64_t at = g_cycle;
      uint32_t st = crd(R_IRQ_ST), state = crd(R_STATE) & 7;
      if (!o.irq) st = state == 2 ? 2 : state == 3 ? 1 : state == 4 ? 4 : 0;
      if (st & 2) {
        CHECK(state == 2, "YIELD interrupt in state %u", state);
        r.yield_at.push_back(at);
        r.yield_ids.push_back(crd(R_YID));
        cycles((int)urand(0, 150));
        if (o.irq) cwr(R_IRQ_ST, 2);
        if (o.on_yield && o.on_yield(r)) { cwr(R_CTRL, 4); continue; }
        r.resume_at.push_back(g_cycle);
        cwr(R_CTRL, 2);
      } else if (st & 1) {
        CHECK(state == 3, "DONE interrupt in state %u", state);
        r.done = true; r.end_at = at;
        if (o.irq) cwr(R_IRQ_ST, 1);
        break;
      } else if (st & 4) {
        CHECK(state == 4, "ERROR interrupt in state %u", state);
        r.error = true;
        r.err = crd(R_ERR); r.erri = crd(R_ERRI); r.pc = crd(R_PC);
        if (o.irq) cwr(R_IRQ_ST, 4);
        break;
      } else {
        fatal("interrupt with IRQ_STATUS %x", st);
      }
    }
    CHECK(!T->irq_host, "irq_host still high after the status was cleared");
    r.head = crd(R_THEAD);
    r.lost = crd(R_TLOST);
    for (int i = 0; i < 7; i++) r.cnt[i] = crd64(R_CNT + 8 * i);
    return r;
  }

  std::vector<uint64_t> trace(const Opts& o, uint32_t head) {
    std::vector<uint64_t> v;
    uint32_t first = head > o.twords ? head - o.twords : 0;
    for (uint32_t i = first; i < head; i++) v.push_back(mem.rd64(o.taddr + 8ull * (i % o.twords)));
    return v;
  }

  // The reference: everything a finished program must have done.
  void check(const Prog& p, const Run& r, const Opts& o, bool with_trace = true) {
    CHECK(r.done, "program failed: error %u info %x pc %u", r.err, r.erri, r.pc);
    size_t idx[NL];
    for (int l = 0; l < NL; l++) idx[l] = r.base[l];
    std::vector<const Job*> run_jobs;           // in program order
    std::vector<int> run_lanes;
    uint64_t maxwait = 0, last_start = 0;
    const Job* last[NL] = {};
    const Job* waited_upto[NL] = {};
    size_t y = 0, regw = 0;
    std::vector<std::pair<int, int>> ev = {{EV_BEGIN, 0}};
    auto wait_lane = [&](int l) {
      if (last[l]) { maxwait = std::max(maxwait, last[l]->done); waited_upto[l] = last[l]; }
    };
    for (const Cmd& c : p.cmds) {
      switch (c.op) {
        case OP_REGS:
          for (int i = 0; i < c.n; i++) shadow[c.lane][i] = c.data[i];
          regw += c.n;
          break;
        case OP_REGSO:
          for (int i = 0; i < c.n; i++) shadow[c.lane][c.first + i] = c.data[i];
          regw += c.n;
          break;
        case OP_CALC:
          for (int i = 0; i < c.n; i++) {
            const uint32_t* e = &c.data[4 * i];
            uint64_t v = calc_value(e, o.vars);
            int rr = (int)(e[0] & 127);
            shadow[c.lane][rr] = (uint32_t)v;
            regw++;
            if ((e[0] >> 7) & 1) { shadow[c.lane][rr + 1] = (uint32_t)(v >> 32); regw++; }
          }
          break;
        case OP_START: {
          int l = c.lane;
          CHECK(idx[l] < K[l].jobs.size(), "lane %d: job %zu never started", l, idx[l] - r.base[l]);
          const Job& j = K[l].jobs[idx[l]++];
          for (int i = 0; i < REGS_MAX; i++)
            CHECK(j.regs[i] == shadow[l][i], "lane %d job %zu: argument %d is %08x, expected %08x",
                  l, idx[l] - 1 - r.base[l], i, j.regs[i], shadow[l][i]);
          CHECK(j.start > maxwait, "lane %d: a job started at %llu before a waited job was done (%llu)", l,
                (unsigned long long)j.start, (unsigned long long)maxwait);
          CHECK(!last[l] || j.start > last[l]->done, "lane %d: two jobs at once", l);
          CHECK(j.start > last_start, "jobs started out of program order");
          if (y > 0) CHECK(j.start > r.resume_at[y - 1], "a job started before its YIELD's RESUME");
          CHECK(j.done != 0 && j.done < r.end_at, "lane %d: a job not done before DONE", l);
          last_start = j.start;
          last[l] = &j;
          run_jobs.push_back(&j);
          run_lanes.push_back(l);
          ev.push_back({EV_START, l});
          break;
        }
        case OP_WAIT: wait_lane(c.lane); break;
        case OP_WAITALL: for (int l = 0; l < NL; l++) if ((c.n >> l) & 1) wait_lane(l); break;
        case OP_YIELD:
          CHECK(y < r.yield_at.size(), "YIELD %zu never came", y);
          CHECK(r.yield_ids[y] == (uint32_t)c.n, "YIELD_ID %u, expected %d", r.yield_ids[y], c.n);
          CHECK(last_start <= r.yield_at[y] + 2, "a job before a YIELD started after its interrupt");
          for (int l = 0; l < NL; l++)
            if (waited_upto[l]) CHECK(waited_upto[l]->done < r.yield_at[y], "a waited job not done at YIELD");
          ev.push_back({EV_YIELD, c.n & 0xFFF});
          ev.push_back({EV_RESUME, c.n & 0xFFF});
          y++;
          break;
        case OP_MARK: ev.push_back({EV_MARK, c.n & 0xFFF}); break;
        case OP_END: ev.push_back({EV_END, 0}); break;
        default: break;
      }
    }
    CHECK(y == r.yield_at.size(), "%zu YIELDs, expected %zu", r.yield_at.size(), y);
    for (int l = 0; l < NL; l++)
      CHECK(idx[l] == K[l].jobs.size(), "lane %d: %zu extra jobs", l, K[l].jobs.size() - idx[l]);
    CHECK(r.cnt[C_CALLS] == run_jobs.size(), "CALLS %llu, expected %zu", (unsigned long long)r.cnt[C_CALLS], run_jobs.size());
    CHECK(r.cnt[C_REGW] == regw, "REG_WORDS %llu, expected %zu", (unsigned long long)r.cnt[C_REGW], regw);
    CHECK(r.lost == 0, "TRACE_LOST %u", r.lost);

    // Trace
    if (!with_trace) return;
    if (o.taddr == 0) { CHECK(r.head == 0, "TRACE_HEAD %u with the trace off", r.head); return; }
    CHECK(r.head % 8 == 0 && r.head <= o.twords, "TRACE_HEAD %u", r.head);
    auto recs = trace(o, r.head);
    size_t e = 0, s = 0, done_n = 0;
    std::vector<size_t> jobs_by_lane[NL];
    for (size_t i = 0; i < run_jobs.size(); i++) jobs_by_lane[run_lanes[i]].push_back(i);
    size_t done_idx[NL] = {};
    std::vector<uint64_t> start_rec(run_jobs.size());
    uint64_t prev_t = 0;
    bool pad = false;
    for (uint64_t rec : recs) {
      int evc = (int)(rec >> 60), arg = (int)((rec >> 48) & 0xFFF);
      uint64_t t = rec & 0xFFFF'FFFF'FFFFull;
      if (evc == EV_PAD) { CHECK(rec == 0, "padding record %016llx", (unsigned long long)rec); pad = true; continue; }
      CHECK(!pad || (ev[e - 1].first == EV_YIELD || ev[e - 1].first == EV_END),
            "padding not at a flush (after event %zu)", e);
      pad = false;
      if (evc == EV_DONE) {
        CHECK(arg < NL && done_idx[arg] < jobs_by_lane[arg].size(), "unexpected DONE lane %d", arg);
        size_t ji = jobs_by_lane[arg][done_idx[arg]++];
        CHECK(ji < s, "DONE before its START");
        const Job& j = *run_jobs[ji];
        int64_t d_trace = (int64_t)t - (int64_t)start_rec[ji], d_job = (int64_t)(j.done - j.start);
        CHECK(std::llabs(d_trace - d_job) <= 12, "DONE time: %lld cycles in the trace, %lld in the kernel",
              (long long)d_trace, (long long)d_job);
        done_n++;
        continue;
      }
      CHECK(e < ev.size() && ev[e].first == evc && ev[e].second == arg,
            "trace record %zu: event %d %d, expected %d %d", e, evc, arg,
            e < ev.size() ? ev[e].first : -1, e < ev.size() ? ev[e].second : -1);
      CHECK(t >= prev_t, "trace time went back");
      prev_t = t;
      if (evc == EV_START) start_rec[s++] = t;
      e++;
    }
    CHECK(e == ev.size(), "%zu trace events, expected %zu", e, ev.size());
    CHECK(done_n == run_jobs.size(), "%zu DONE records, expected %zu", done_n, run_jobs.size());
  }

  void check_host_writes() {
    host_drain();
    for (auto& h : hwrites) {
      CHECK(h.resp >= 0, "host write never answered");
      bool seen = K[h.lane].scratch.count(h.val) != 0;
      if (h.resp == 0) { CHECK(seen, "lane %d: host write OKAY but not seen", h.lane); n_host_ok++; }
      else { CHECK(!seen && built(h.lane), "lane %d: host write SLVERR but seen", h.lane); n_host_rej++; }
    }
    hwrites.clear();
  }
};

// ---------------------------------------------------------------------------
// Random programs
// ---------------------------------------------------------------------------
static std::vector<uint32_t> rnd_words(int n) {
  std::vector<uint32_t> d(n);
  for (auto& x : d) x = (uint32_t)rng();
  return d;
}

static Prog gen(int calls, int& yid) {
  Prog p;
  std::vector<int> lanes;
  for (int l = 0; l < NL; l++) if (built(l) && coin(0.8)) lanes.push_back(l);
  if (lanes.empty()) lanes.push_back(0);
  int bs[NL];
  for (int l = 0; l < NL; l++) bs[l] = (int)urand(1, REGS_MAX);
  int all = 0;
  for (int l : lanes) all |= 1 << l;
  int burst = (int)urand(0, 3);   // 0: waits after each call; else start several lanes, then wait
  for (int c = 0; c < calls; c++) {
    int l = lanes[urand(0, lanes.size() - 1)];
    double x = std::uniform_real_distribution<double>(0, 1)(rng);
    if (x < 0.25) p.regs(l, rnd_words(coin(0.05) ? 0 : bs[l]));
    else if (x < 0.85) {
      int first = (int)urand(0, bs[l] - 1);
      p.regso(l, first, rnd_words((int)urand(0, bs[l] - first)));
    }
    if (coin(0.15)) {                            // computed arguments (ISA 2)
      std::vector<uint32_t> d;
      for (int k = (int)urand(1, 4); k > 0; k--) {
        bool w64 = coin(0.4);
        auto e = calc_entry((int)urand(0, REGS_MAX - 1 - (int)w64), w64, (int)urand(0, 3), (int)urand(0, 8),
                            (int)urand(0, 40) - 8, (uint32_t)urand(0, 0xFFFF), coin(0.5) ? (uint32_t)urand(1, 0xFFFF) : 0,
                            rng());
        d.insert(d.end(), e.begin(), e.end());
      }
      p.calc(l, d);
    }
    if (coin(0.03)) p.nop();
    p.start(l);
    if (coin(0.05)) p.mark((int)urand(0, 65535));
    double wsel = std::uniform_real_distribution<double>(0, 1)(rng);
    if (burst == 0 || wsel < 0.3) p.wait(l);
    else if (wsel < 0.5) p.waitall((int)urand(0, all) & all);
    else if (wsel < 0.6) p.wait(lanes[urand(0, lanes.size() - 1)]);
    if (coin(0.04)) {
      if (coin(0.5)) p.waitall(all);
      p.yield(yid++ & 0xFFFF);
    }
  }
  if (coin(0.5)) p.waitall(all);
  p.end();
  return p;
}

static uint64_t rnd_addr(int words) {
  int ch = (int)urand(0, 3);
  uint64_t a = ((uint64_t)ch << 36) + 0x1000'0000ull + urand(0, 1u << 20) * 16;   // clear of the trace rings
  if (coin(0.3)) a = ((a >> 12) << 12) + 4096 - 16 * urand(1, 20);   // just before a 4 KiB boundary
  (void)words;
  return a;
}

// ---------------------------------------------------------------------------
// Directed tests
// ---------------------------------------------------------------------------
static void expect_error(Tb& tb, const Prog& p, uint32_t code, const char* what, Opts o = Opts(), int pc = -1) {
  Run r = tb.run(p, 0x10'0000'0000ull + urand(0, 4095) * 64, o);
  CHECK(r.error && r.err == code, "%s: expected error %u, got %s %u (info %x)", what, code,
        r.done ? "DONE" : "error", r.err, r.erri);
  if (pc >= 0) CHECK((int)r.pc == pc, "%s: PC %u, expected %d", what, r.pc, pc);
  tb.cwr(R_CTRL, 8);    // RESET
  for (int i = 0; (tb.crd(R_STATE) & 7) != 0; i++) CHECK(i < 1000, "%s: RESET does not return to IDLE", what);
  CHECK(tb.crd(R_LANES) >> 16 == 0, "%s: lanes still owned after RESET", what);
  for (int l = 0; l < NL; l++) tb.kernel_idle(l);
  tb.resync();
  if (!quiet) printf("  %-34s error %u (info %x, pc %u)\n", what, r.err, r.erri, r.pc);
}

static void directed(Tb& tb) {
  if (!quiet) printf("directed tests:\n");
  const int L0 = 0, L2 = 2, L3 = 3, L4 = 4;

  // Errors found by the decoder
  { Prog p; p.raw = {hdr(OP_NOP, 0, 0), hdr(10, 0, 0)}; expect_error(tb, p, E_OPCODE, "bad opcode", Opts(), 1); }
  // CALC: a register past word 123 (the high word of word 123), its operands past PROG_WORDS, a lane
  {
    Prog p; p.calc(0, calc_entry(123, true, 0, 0, 0, 1, 0, 0)); p.end();
    expect_error(tb, p, E_RANGE, "CALC past word 123");
  }
  { Prog p; p.raw = {hdr(OP_CALC, 0, 1), 5, 1, 0}; expect_error(tb, p, E_PASTEND, "CALC past PROG_WORDS"); }
  { Prog p; p.raw = {hdr(OP_CALC, 7, 1), 5, 1, 0, 0, hdr(OP_END, 0, 0)}; expect_error(tb, p, E_LANE, "CALC of lane 7"); }
  {   // a decode step's arguments (doc/plans/CONV8_WIDE_PLAN.md §9): keys = min(roundup(pos + 1, 16), 1024),
      // the mask pos + 1 | 1 << 16, a cache row's address base + pos * 64 — at three positions
    const uint64_t base = 0x20'1234'5000ull;
    for (uint32_t pos : {0u, 15u, 16u, 1000u, 1023u}) {
      Prog p;
      std::vector<uint32_t> d, e;
      e = calc_entry(20, false, 0, 4, 1, 1, 1024, 0);       d.insert(d.end(), e.begin(), e.end());
      e = calc_entry(30, false, 0, 0, 1, 1, 0, 1u << 16);   d.insert(d.end(), e.begin(), e.end());
      e = calc_entry(2, true, 0, 0, 0, 64, 0, base);        d.insert(d.end(), e.begin(), e.end());
      p.regso(L2, 0, rnd_words(40));
      p.calc(L2, d);
      p.start(L2); p.wait(L2); p.end();
      Opts o; o.vars[0] = pos; o.vars[3] = 77;
      Run r = tb.run(p, rnd_addr(80), o);
      tb.check(p, r, o);
      const Job& j = K[L2].jobs.back();
      uint32_t keys = std::min((pos + 16u) / 16u * 16u, 1024u);
      uint64_t a = base + 64ull * pos;
      CHECK(j.regs[20] == keys && j.regs[30] == ((pos + 1u) | 1u << 16) && j.regs[2] == (uint32_t)a &&
            j.regs[3] == (uint32_t)(a >> 32), "CALC at pos %u: %u %x %08x%08x", pos, j.regs[20], j.regs[30],
            j.regs[3], j.regs[2]);
      CHECK(tb.crd(R_VAR) == pos && tb.crd(R_VAR + 12) == 77, "VAR0 / VAR3 read back");
    }
    if (!quiet) printf("  %-34s ok\n", "CALC: a decode step's arguments");
  }
  if (!built(1)) {
    { Prog p; p.raw = {hdr(OP_START, 1, 0), hdr(OP_END, 0, 0)}; expect_error(tb, p, E_LANE, "unbuilt lane (START 1)", Opts(), 0); }
    { Prog p; p.raw = {hdr(OP_WAITALL, 0, 0x2), hdr(OP_END, 0, 0)}; expect_error(tb, p, E_LANE, "WAITALL of an unbuilt lane"); }
  }
  { Prog p; p.raw = {hdr(OP_REGS, 7, 1), 5, hdr(OP_END, 0, 0)}; expect_error(tb, p, E_LANE, "lane out of range (REGS 7)"); }
  { Prog p; p.raw = {hdr(OP_WAIT, 5, 0), hdr(OP_END, 0, 0)}; expect_error(tb, p, E_LANE, "lane out of range (WAIT 5)"); }
  { Prog p; p.raw = {hdr(OP_WAITALL, 0, 0x20), hdr(OP_END, 0, 0)}; expect_error(tb, p, E_LANE, "WAITALL of lane 5"); }
  { Prog p; p.raw = {hdr(OP_REGS, 0, 125)}; expect_error(tb, p, E_RANGE, "REGS of 125 words"); }
  { Prog p; p.raw = {hdr(OP_REGSO, 0, 5), 120, 1, 2, 3, 4, 5, hdr(OP_END, 0, 0)}; expect_error(tb, p, E_RANGE, "REGSO past word 123"); }
  { Prog p; p.raw = {hdr(OP_REGS, 2, 3), 1, 2}; expect_error(tb, p, E_PASTEND, "REGS past PROG_WORDS"); }
  { Prog p; p.raw = {hdr(OP_START, 3, 0)}; expect_error(tb, p, E_PASTEND, "no END (a job in flight)"); }
  { Prog p; p.raw = {hdr(OP_NOP, 0, 0)}; expect_error(tb, p, E_PASTEND, "one NOP, no END"); }

  // The watchdog
  {
    K[L2].lat_q.push_back(20000);
    Prog p; p.start(L2); p.wait(L2); p.end();
    Opts o; o.timeout = 500;
    expect_error(tb, p, E_WATCHDOG, "watchdog (a job of 20000 cycles)", o);
  }
  // A fetch error: the program's second 256-byte block answers SLVERR
  {
    Prog p;
    for (int i = 0; i < 40; i++) { p.regs(L0, rnd_words(3)); p.start(L0); p.wait(L0); }
    p.end();
    uint64_t a = 0x20'0000'0000ull;
    tb.mem.err_lo = a + 256; tb.mem.err_hi = a + 512;
    Run r = tb.run(p, a);
    tb.mem.err_lo = tb.mem.err_hi = 0;
    CHECK(r.error && r.err == E_FETCH, "fetch error: got %s %u", r.done ? "DONE" : "error", r.err);
    tb.cwr(R_CTRL, 8);
    tb.kernel_idle(L0);
    tb.resync();
    if (!quiet) printf("  %-34s error %u\n", "fetch error", r.err);
  }
  // A trace write error
  {
    Prog p; p.regs(L0, rnd_words(2)); p.start(L0); p.wait(L0); p.end();
    tb.wr.b_err = 1;
    Run r = tb.run(p, 0x21'0000'0000ull);
    CHECK(r.error && r.err == E_TRACE, "trace error: got %s %u", r.done ? "DONE" : "error", r.err);
    tb.cwr(R_CTRL, 8);
    tb.kernel_idle(L0);
    tb.resync();
    if (!quiet) printf("  %-34s error %u\n", "trace write error", r.err);
  }
  // A kernel's error response: to an argument write, and to the takeover's read of ISR
  {
    K[L3].werr_addr = 0x18;
    Prog p; p.regs(L3, rnd_words(5)); p.start(L3); p.wait(L3); p.end();
    size_t n0 = K[L3].jobs.size();
    expect_error(tb, p, E_KACCESS, "kernel write error (lane 3, 0x18)");
    CHECK(K[L3].jobs.size() == n0, "a job started after a write error");
    K[L4].rerr_addr = 0x0C;
    Prog q; q.start(L4); q.end();
    expect_error(tb, q, E_KACCESS, "kernel read error (lane 4, ISR)");
  }
  {
    K[L3].werr_addr = 0x18;
    Prog p; p.regs(L3, rnd_words(5)); p.end();
    Run r = tb.run(p, 0x10'0000'4000ull);
    CHECK(r.error && r.err == E_KACCESS && r.erri == ((2u << 16) | (0x18u << 4) | 3u),
          "ERR_INFO %x after a write error", r.erri);
    tb.cwr(R_CTRL, 8);
    tb.kernel_idle(L3);
    tb.resync();
  }
  // A completion nobody issued: lane 0 is owned (its registers written), then
  // its line rises while the program waits on lane 2; the START on lane 0 stops.
  {
    K[L2].lat_q.push_back(3000);
    Prog p; p.regs(L0, rnd_words(2)); p.start(L2); p.wait(L2); p.start(L0); p.wait(L0); p.end();
    size_t n0 = K[L0].jobs.size();
    Opts o; o.during = [](Run&) { K[0].spur = true; };
    expect_error(tb, p, E_IRQ, "kernel interrupt with no job", o);
    CHECK(K[L0].jobs.size() == n0, "a job started on a lane with its line high");
    CHECK(!(tb.T->irq_k & 1), "lane 0's line still high after RESET");
  }
  // ABORT while a long job runs: the next START never comes
  {
    K[L3].lat_q.push_back(4000);
    Prog p; p.start(L3); p.wait(L3); p.start(L3); p.wait(L3); p.end();
    size_t n0 = K[L3].jobs.size();
    Opts o; o.during = [&tb](Run&) { tb.cwr(R_CTRL, 4); };
    expect_error(tb, p, E_ABORT, "ABORT during a WAIT", o);
    CHECK(K[L3].jobs.size() == n0 + 1, "ABORT: %zu jobs ran, expected 1", K[L3].jobs.size() - n0);
  }
  // ABORT at a YIELD, with a job in flight
  {
    K[L0].lat_q.push_back(1500);
    Prog p; p.start(L0); p.yield(77); p.start(L0); p.wait(L0); p.end();
    size_t n0 = K[L0].jobs.size();
    Opts o; o.on_yield = [](Run&) { return true; };
    expect_error(tb, p, E_ABORT, "ABORT at a YIELD", o);
    CHECK(K[L0].jobs.size() == n0 + 1, "ABORT at YIELD: %zu jobs ran", K[L0].jobs.size() - n0);
  }
  // Takeover of a kernel the host left running
  {
    K[L4].lat_q.push_back(3000);
    CHECK(tb.hop(L4, true, 0x00, 1) == 0, "host Start refused");
    tb.cycles(20);
    Prog p; p.start(L4); p.end();
    size_t n0 = K[L4].jobs.size();
    expect_error(tb, p, E_BUSY, "takeover of a busy kernel");
    CHECK(K[L4].jobs.size() == n0, "a job started on a busy kernel");
  }
  // Takeover of a kernel with ISR bits left set (done and ready), GIE on:
  // its line reaches the host until the sequencer owns the lane.
  {
    K[L0].lat_q.push_back(5);
    CHECK(tb.hop(L0, true, 0x08, 3) == 0 && tb.hop(L0, true, 0x04, 1) == 0, "host IER / GIE");
    CHECK(tb.hop(L0, true, 0x00, 1) == 0, "host Start");
    tb.kernel_idle(L0);
    CHECK(tb.T->kirq_host & 1, "no host interrupt after the host's job");
    uint32_t isr; tb.hop(L0, false, 0x0C, 0, &isr);
    CHECK(isr == 3, "ISR %u after the host's job", isr);
    Prog p; p.regs(L0, rnd_words(4)); p.start(L0); p.wait(L0); p.end();
    Opts o;
    Run r = tb.run(p, 0x22'0000'0000ull, o);
    tb.check(p, r, o);
    CHECK(!(tb.T->kirq_host & 1) && !(tb.T->irq_k & 1), "line still high after the program");
    uint32_t gie, ier; tb.hop(L0, false, 0x04, 0, &gie); tb.hop(L0, false, 0x08, 0, &ier); tb.hop(L0, false, 0x0C, 0, &isr);
    CHECK(gie == 0 && ier == 1 && isr == 0, "after a program: GIE %u IER %u ISR %u", gie, ier, isr);
    if (!quiet) printf("  %-34s ok\n", "takeover with ISR bits set");
  }
  // The host's writes to an owned lane are refused, its reads served.
  {
    K[L2].lat_q.push_back(3000);
    std::vector<uint32_t> d = rnd_words(4);
    Prog p; p.regs(L2, d); p.start(L2); p.wait(L2); p.end();
    int wr_resp = -1, rd_resp = -1, other = -1; uint32_t rdv = 0;
    Opts o;
    o.during = [&](Run&) {
      for (int i = 0; !((tb.crd(R_STATE) >> 8) & (1 << L2)); i++) CHECK(i < 100, "lane 2 never in flight");
      wr_resp = tb.hop(L2, true, 0x3F0, 0xABCD0001);
      rd_resp = tb.hop(L2, false, 0x14, 0, &rdv);
      other   = tb.hop(L0, true, 0x3F0, 0xABCD0002);
    };
    Run r = tb.run(p, 0x23'0000'0000ull, o);
    tb.check(p, r, o);
    CHECK(wr_resp == 2 && !K[L2].scratch.count(0xABCD0001), "a host write to an owned lane: response %d", wr_resp);
    CHECK(rd_resp == 0 && rdv == d[1], "a host read of an owned lane: response %d value %08x", rd_resp, rdv);
    CHECK(other == 0 && K[L0].scratch.count(0xABCD0002), "a host write to a lane not owned: response %d", other);
    CHECK(r.cnt[C_REJ] == 1, "HOST_WR_REJ %llu", (unsigned long long)r.cnt[C_REJ]);
    CHECK(tb.hop(L2, true, 0x3F0, 0xABCD0003) == 0, "the lane not handed back after END");
    if (!quiet) printf("  %-34s ok\n", "host access to an owned lane");
  }
  // START while running is ignored; RESET in DONE and IDLE; IRQ_ENABLE = 0.
  {
    K[L3].lat_q.push_back(800);
    Prog p; p.regs(L3, rnd_words(2)); p.start(L3); p.wait(L3); p.end();
    Opts o; o.during = [&tb](Run&) { tb.cwr(R_CTRL, 1); };
    Run r = tb.run(p, 0x24'0000'0000ull, o);
    tb.check(p, r, o);
    for (const char* what : {"RESET in DONE", "RESET in IDLE"}) {
      tb.cwr(R_CTRL, 8);
      for (int i = 0; (tb.crd(R_STATE) & 7) != 0; i++) CHECK(i < 10, "%s", what);
    }
    Opts q; q.irq = false;
    Prog p2; p2.regs(L4, rnd_words(3)); p2.start(L4); p2.yield(5); p2.wait(L4); p2.end();
    Run r2 = tb.run(p2, 0x24'0000'1000ull, q);
    tb.check(p2, r2, q);
    if (!quiet) printf("  %-34s ok\n", "START while running, RESET, polling");
  }
  // The trace off, and a ring of 8 records (it wraps): the same records as a
  // large ring's last 8.
  {
    Prog p;
    int yid = 0;
    p = gen(30, yid);
    Opts big;
    uint64_t lines0 = tb.wr.lines;
    Opts off; off.taddr = 0;
    Run r0 = tb.run(p, 0x25'0000'0000ull, off);
    tb.check(p, r0, off);
    CHECK(tb.wr.lines == lines0, "trace writes with the trace off");
    Run r1 = tb.run(p, 0x25'0000'0000ull, big);
    tb.check(p, r1, big);
    auto full = tb.trace(big, r1.head);
    Opts small; small.taddr = 0x31'0000'0000ull; small.twords = 8;
    Run r2 = tb.run(p, 0x25'0000'0000ull, small);
    tb.check(p, r2, small, false);
    CHECK(r2.head == r1.head, "small ring: TRACE_HEAD %u, expected %u", r2.head, r1.head);
    auto ring = tb.trace(small, r2.head);
    for (int i = 0; i < 8; i++) {
      uint64_t a = full[full.size() - 8 + i], b = ring[i];
      CHECK((a >> 48) == (b >> 48), "small ring record %d: %016llx, expected event %016llx", i,
            (unsigned long long)b, (unsigned long long)a);
    }
    if (!quiet) printf("  %-34s ok (%u records)\n", "trace off / ring wrap", r1.head);
  }
}

// ---------------------------------------------------------------------------
// The cost of a call: n register words, Start, wait (0-cycle jobs)
// ---------------------------------------------------------------------------
static double call_cycles(Tb& tb, int words, int calls) {
  K[0].p_long = 0; K[0].lat_lo = K[0].lat_hi = 0;
  Prog p;
  for (int c = 0; c < calls; c++) { p.regso(0, 0, rnd_words(words)); p.start(0); p.wait(0); }
  p.end();
  Opts o;
  Run r = tb.run(p, 0x26'0000'0000ull, o);
  tb.check(p, r, o);
  auto recs = tb.trace(o, r.head);
  uint64_t t0 = 0, t1 = 0; int n = 0;
  for (uint64_t rec : recs) {
    int ev = (int)(rec >> 60);
    uint64_t t = rec & 0xFFFF'FFFF'FFFFull;
    if (ev == EV_START) { if (n == 1) t0 = t; if (n == calls - 1) t1 = t; n++; }
  }
  K[0].p_long = 0.05; K[0].lat_lo = 0; K[0].lat_hi = 30;
  return (double)(t1 - t0) / (calls - 2);
}

int main(int argc, char** argv) {
  uint64_t seed = 1;
  int programs = 200;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&] { if (i + 1 >= argc) fatal("missing value for %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--seed") seed = std::stoull(next());
    else if (a == "--programs") programs = std::stoi(next());
    else if (a == "--quiet") quiet = true;
    else if (a[0] == '+') continue;
    else fatal("unknown argument %s", a.c_str());
  }
  rng.seed(seed);
  Tb tb(argc, argv);
  tb.reset();

  CHECK(tb.crd(R_ID) == 0x53455131, "ID %08x", tb.crd(R_ID));
  uint32_t ver = tb.crd(R_VERSION);
  CHECK(ver == ((LANES << 16) | (NL << 8) | 2), "VERSION %08x", ver);       // ISA 2: CALC
  CHECK((tb.crd(R_STATE) & 7) == 0, "not IDLE after reset");

  // Random programs, with the host's traffic beside them.
  int yid = 1;
  uint64_t calls = 0, words = 0, cyc = 0, rej = 0, yields = 0;
  tb.traffic = true;
  for (int i = 0; i < programs; i++) {
    int ncalls = coin(0.1) ? (int)urand(150, 400) : (int)urand(1, 60);
    Prog p = gen(ncalls, yid);
    Opts o;
    if (coin(0.2)) o.taddr = 0;
    for (auto& v : o.vars) v = coin(0.7) ? (uint32_t)urand(0, 5000) : (uint32_t)rng();
    Run r = tb.run(p, rnd_addr((int)p.words().size()), o);
    tb.check(p, r, o);
    calls += r.cnt[C_CALLS]; words += p.words().size(); cyc += r.end_at - r.start_at; rej += r.cnt[C_REJ];
    yields += r.yield_at.size();
    // Between programs the host writes arguments (every lane is its own again).
    tb.traffic = false;
    tb.host_drain();
    for (int k = (int)urand(0, 3); k > 0; k--) {
      int l = (int)urand(0, NL - 1), i2 = (int)urand(0, REGS_MAX - 1);
      uint32_t v = (uint32_t)rng();
      CHECK(tb.hop(l, true, 0x10 + 4 * i2, v) == 0, "lane %d: host write refused between programs", l);
      tb.shadow[l][i2] = v;
    }
    tb.check_host_writes();
    tb.traffic = true;
  }
  tb.traffic = false;
  tb.check_host_writes();
  printf("random programs: %d, %llu calls, %llu yields, %llu program words, %llu cycles; "
         "host: %llu writes served, %llu refused, %llu reads (fetch: %llu bursts, trace: %llu lines)\n",
         programs, (unsigned long long)calls, (unsigned long long)yields, (unsigned long long)words,
         (unsigned long long)cyc, (unsigned long long)tb.n_host_ok, (unsigned long long)tb.n_host_rej,
         (unsigned long long)tb.n_host_rd, (unsigned long long)tb.rd.bursts, (unsigned long long)tb.wr.lines);
  (void)rej;

  directed(tb);

  double c4 = call_cycles(tb, 4, 40), c28 = call_cycles(tb, 28, 40), c100 = call_cycles(tb, 100, 40);
  double per_word = (c100 - c4) / 96.0;
  printf("call cost (REGSO n, START, WAIT on a 0-cycle job): n=4 %.1f, n=28 %.1f, n=100 %.1f cycles; "
         "%.2f cycles a register word, %.1f a call besides\n", c4, c28, c100, per_word, c4 - 4 * per_word);
  printf("PASS (seed %llu)\n", (unsigned long long)seed);
  return 0;
}
