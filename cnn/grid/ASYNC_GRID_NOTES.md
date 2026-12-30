# core_grid_async.sv — async global loads on the atom13 grid core

Files (originals untouched; checksums verified before and after):
- `core_grid_async.sv` — module `nsm_full`, same ports as `core_grid.sv`, plus `parameter int ASYNC_GLD = 1`.
- `core_grid_async.diff` — `diff -u core_grid.sv core_grid_async.sv`.
- `tb/tb_grid_async.sv` — self-checking testbench (A: ASYNC_GLD=1, B: ASYNC_GLD=0, optional pristine reference in lockstep).
- `tb/run_grid_async.sh` — Verilator build+run (`BUILD=<dir>`, `LOCKSTEP=0` to skip the reference).

## What was ported from nsm_full.sv
Single-entry async global load unit (LD any width, LD128), per-warp scoreboard with replay/sleep,
round-robin unit reservation, RF writeback in free cycles of the single write port,
MEMBAR waits for the warp's own load (RZ included), drain before CTA end and before BAR.SYNC release,
error abort after the in-flight access is acked, non-synthesis collision assertions.

## Grid-specific adaptations
- **Which loads go async:** LD / 0x62 / LD128 in explicit global space; generic (flat) loads only when
  every active lane resolves to global and passes the blocking LSU's range checks (else blocking LSU,
  so error codes/err_pc are unchanged). 0x62 is handled exactly like LD in the baseline datapath, so it
  is included; exclude it in `gld_op` if its semantics should keep it blocking.
- **Who waits for the unit (drain):** every instruction that may use the global bus and is not captured:
  global/local/generic LD/ST of any width, global atomics. Shared and const accesses don't wait.
- **Scoreboard:** sources from `need`/`slot_reg` (covers the atomic CAS compare register inst[7:0]);
  destinations listed for every atom13 opcode that writes the RF (incl. 0x12 two-word, CVTA, ATOM).
- **BAR.SYNC:** per CTA — a CTA is not released while the unit holds a load of one of its warps;
  other CTAs keep running/releasing.
- **Sidebands:** while the unit drives the bus, `gmem_local=0`, `gmem_atom=0`, `acomp=0`,
  `acmd`=the load's captured inst[11:8] (what the blocking LSU would show). All held until ack.
- **Shared atomics** now compute with `inst[11:8]` instead of the `acmd` output port (found by the TB:
  the port carries the async load's command while the unit owns the bus). Identical when ASYNC_GLD=0.
- **Fairness fix vs nsm_full:** a waiting warp keeps its ticket (`w_uwait`) until it claims the unit
  (nsm_full clears all tickets on every wake). With 8 contending warps the TB measured 9 grants to
  others while one warp waited (bound 7) before the fix.

## Verification run here (Verilator 5.032, `--binary --timing`; Icarus cannot parse core_grid.sv)
`tb/run_grid_async.sh` — ALL TESTS PASSED; ASYNC_GLD=0 matched pristine `core_grid.sv` on every output
every cycle (813,105 cycles, all tests). Tests T1–T13: overlap (another warp's ALU writeback while a
load waits for a delayed ack; async faster), comb-ack/random latency, hazards/masks/widths/RZ,
ordering/MEMBAR/BAR/EXIT-with-pending-load, contention + fairness bound, reset in flight,
retire/replay race sweep, MEMBAR behind LD RZ, BAR drain (1 and 2 CTAs, per-CTA hold proven),
divergence/nested/lane-varying loops/partial EXIT, atomics (global+shared, ordering vs async loads,
scoreboard on operands/CAS compare/address, WAW, contended counters as permutations, RED, predicated),
local + generic loads (captured vs fallback counted), errors with a load in flight (err code and err_pc
equal on A and B). Memory model checks request+sideband stability until ack on every transaction.
TB speedups observed (cycles, blocking/async): 1.24x (LD128 + loop, lat 16), 1.43x (2 CTAs),
1.38x (all warps hammering loads), 1.28x (divergent code), 1.09–1.11x (atomics / local+flat heavy).
These are micro-tests, not a CNN prediction.

Mutation check (each mutant must fail the TB):
| mutant | result |
|---|---|
| MEMBAR ignores own load | killed (MEMBAR monitor) |
| BAR release ignores the CTA's load | killed (BAR monitor) |
| sideband mux removed (acmd follows inst) | killed (bus model: sideband changed before ack) |
| scoreboard ignores source registers | killed (data) |
| scoreboard ignores atomic slot 4 (CAS compare) | killed (data) |
| no drain for non-captured global-bus users | killed (core assertion: two bus masters) |
| async RF write allowed during S_RD | killed only by the TB's RF-port monitor; data checks alone saw just 2 same-bank collisions in the suite and stayed green |
| generic check `[63:40]` -> `[63:42]` | survives; equivalent mutant (generic shared/local addresses always fail the global range check) |

## Limitations
- Not run: the 16-NSM CNN, any gate-level/synthesis flow (Yosys not attempted on this SV), formal
  equivalence. ASYNC_GLD=0 exactness is shown by lockstep simulation over the TB's programs only.
- Testbench uses NUM_WARPS=64 (the grid core hard-codes 64-warp structures), stride 64,
  ≤ 2 CTAs, up to 8 live warps; real-chip memory latency/backpressure only modelled as random 0..40.
- One load in flight per core (single-entry unit), as in nsm_full; stores/atomics/local ops serialize
  behind it. Local and shared loads stay blocking.
- In error runs, A and B may execute a different number of interleaved instructions before the fault
  (same err/err_pc); transaction counts then differ because A aborts its load.
- `cycle_count`-dependent code (S2R clock) naturally differs between ASYNC_GLD=0 and 1.
- 0x65 is treated as a NOP (as in the baseline), not as a fence.
- Area: the unit adds 32×64-bit address + 32×4×32-bit data registers and a 32-lane address adder.
