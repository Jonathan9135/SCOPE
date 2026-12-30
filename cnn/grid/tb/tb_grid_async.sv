// tb_grid_async.sv -- self-checking tests for core_grid_async.sv (module nsm_full,
// atom13 grid core) with nonblocking global loads.
//
// Two cores run every test side by side on identical stimuli:
//   dut_a : ASYNC_GLD=1 (async load unit, scoreboard, replay scheduler)
//   dut_b : ASYNC_GLD=0 (blocking LSU, must equal the original core_grid.sv)
// each on its own delayed-ack global memory model (gmem_model_g) that checks
// the bus protocol: request AND every sideband (we, addr, wdata, be,
// gmem_local, gmem_atom, acmd, acomp) held stable until gmem_ack, data valid
// with ack; it executes global atomics (mem_pkg::atomic32) and local memory
// (gmem_local, separate sparse store). Both models use the same seed and are
// restarted before every run, so the k-th transaction of a run gets the same
// latency on A and B (checked: first latency, order-sensitive latency hash).
//
// Checks per run: done/err (+err_pc), explicit expected values per thread,
// final global + local memory image A == B (optionally excluding a window of
// order-dependent atomic return values, checked separately as permutations),
// identical read/write transaction counts and instruction counts.
// Always-on monitors on dut_a:
//   * async RF writeback never in S_CLR / S_RD / S_WB (single RF port, bank row mux);
//   * MEMBAR never retires while the unit holds a load of the issuing warp
//     (any destination, RZ included), and is never held by another warp's load;
//   * no CTA's BAR.SYNC is released while a load of one of its warps is open;
//   * unit grant fairness (bounded grants to others while a warp waits).
// Directed tests: T1/T2 overlap (ALU writeback of another warp while a load
// request waits for gmem_ack, async faster), T3 hazards/masks/widths/RZ,
// T4 ordering/MEMBAR/BAR/EXIT-with-pending-load, T5 contention/fairness,
// T6 reset in flight, T7 retire/replay race sweep, T8 MEMBAR (RZ), T9 BAR
// drain (1 CTA, and 2 CTAs: per-CTA hold), T10 divergence/reconvergence,
// T11 atomics (global/shared, ordering vs async loads, scoreboard on atomic
// operands incl. the CAS compare register), T12 local + generic (flat)
// loads (captured / fallback), T13 errors with a load in flight.
// Any failure ends the simulation with $fatal (nonzero exit status).
//
// +define+LOCKSTEP_REF with nsm_full_ref = the pristine core_grid.sv renamed:
// it runs on dut_b's inputs and must match all of dut_b's outputs every cycle
// (ASYNC_GLD=0 is cycle-identical to the original core). See run_grid_async.sh.
`timescale 1ns/1ps

module gmem_model_g #(parameter int SEED = 1) (
    input  logic        clk, rst_n,
    input  logic        restart,
    input  logic        req, we,
    input  logic [63:0] addr,
    input  logic [31:0] wdata,
    input  logic [3:0]  be,
    input  logic        local_i, atom_i,
    input  logic [3:0]  acmd_i,
    input  logic [31:0] acomp_i,
    output logic        ack,
    output logic [31:0] rdata,
    input  int          lat_min, lat_max
);
    logic [31:0] mem [0:65535];                  // global: byte addresses < 0x40000
    logic [31:0] lmem [longint unsigned];        // local: sparse, word address key
    int          cnt, lat;
    logic [31:0] lfsr;
    int          n_rd, n_wr, n_at, n_loc, n_err;
    int          n_acc, first_lat;
    logic [31:0] lat_hash;
    logic        p_req, p_ack, p_we, p_loc, p_atom;
    logic [63:0] p_addr;
    logic [31:0] p_wdata, p_acomp;
    logic [3:0]  p_be, p_acmd;
    assign ack = req && (cnt >= lat);            // lat 0: combinational ack
    function automatic logic [31:0] lget(input logic [63:0] a);
        longint unsigned k; k = longint'(a >> 2);
        lget = lmem.exists(k) ? lmem[k] : 32'd0;
    endfunction
    always_comb rdata = local_i ? lget(addr) : mem[addr[17:2]];
    function automatic logic [31:0] seed0();     seed0 = 32'(SEED) * 32'h9E3779B9 + 32'd1; endfunction
    function automatic logic [31:0] step(input logic [31:0] x);
        step = {x[30:0], x[31] ^ x[21] ^ x[1] ^ x[0]};
    endfunction
    function automatic int next_lat(input logic [31:0] r);
        next_lat = lat_min + int'(r % 32'(lat_max - lat_min + 1));
    endfunction
    initial n_err = 0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n || restart) begin
            cnt <= 0; lfsr <= step(seed0()); lat <= next_lat(seed0());
            n_rd <= 0; n_wr <= 0; n_at <= 0; n_loc <= 0; n_acc <= 0; first_lat <= -1; lat_hash <= 32'd0;
            p_req <= 1'b0; p_ack <= 1'b0;
            if (rst_n && req) begin
                $display("ERROR gmem%0d: restart with a request on the bus", SEED);
                n_err <= n_err + 1;
            end
        end else begin
            // protocol: once raised, a request and all its sidebands are held until acked
            if (p_req && !p_ack && (!req || addr != p_addr || we != p_we || be != p_be ||
                                    wdata != p_wdata || local_i != p_loc || atom_i != p_atom ||
                                    acmd_i != p_acmd || acomp_i != p_acomp)) begin
                $display("ERROR gmem%0d: request/sideband changed before ack (addr %h->%h req %b loc %b->%b atom %b->%b acmd %h->%h acomp %h->%h)",
                         SEED, p_addr, addr, req, p_loc, local_i, p_atom, atom_i, p_acmd, acmd_i, p_acomp, acomp_i);
                n_err <= n_err + 1;
            end
            if (req && (addr[1:0] != 2'b00 || (!local_i && addr[63:18] != 0) ||
                        (local_i && addr < 64'h8_0000_0000) || (atom_i && (local_i || we || be != 4'hF)))) begin
                $display("ERROR gmem%0d: bad request addr %h local %b atom %b we %b be %h", SEED, addr, local_i, atom_i, we, be);
                n_err <= n_err + 1;
            end
            p_req <= req; p_ack <= ack; p_addr <= addr; p_we <= we; p_be <= be; p_wdata <= wdata;
            p_loc <= local_i; p_atom <= atom_i; p_acmd <= acmd_i; p_acomp <= acomp_i;
            if (req) begin
                if (ack) begin
                    if (atom_i) begin
                        mem[addr[17:2]] <= mem_pkg::atomic32(acmd_i, mem[addr[17:2]], wdata, acomp_i);
                        n_at <= n_at + 1;
                    end else if (we) begin
                        if (local_i) begin
                            logic [31:0] w; w = lget(addr);
                            for (int b = 0; b < 4; b++) if (be[b]) w[8*b +: 8] = wdata[8*b +: 8];
                            lmem[longint'(addr >> 2)] = w;
                        end else
                            for (int b = 0; b < 4; b++) if (be[b]) mem[addr[17:2]][8*b +: 8] <= wdata[8*b +: 8];
                        n_wr <= n_wr + 1;
                    end else n_rd <= n_rd + 1;
                    if (local_i) n_loc <= n_loc + 1;
                    if (cnt != lat) begin
                        $display("ERROR gmem%0d: ack after %0d cycles, latency %0d", SEED, cnt, lat);
                        n_err <= n_err + 1;
                    end
                    if (n_acc == 0) first_lat <= cnt;
                    n_acc    <= n_acc + 1;
                    lat_hash <= lat_hash * 32'd1000003 + 32'(cnt) + 32'd1;
                    lfsr <= step(lfsr);
                    lat  <= next_lat(lfsr);
                    cnt  <= 0;
                end else cnt <= cnt + 1;
            end
        end
    end
endmodule

module tb_grid_async;
    localparam int NWARPS = 64;                // the grid core hard-codes 64 warp slots
    localparam int STRIDE = 64;                // registers per warp (programs use R0..R63)
    localparam int SMID   = 3;
    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // shared stimulus
    logic        imem_we = 0, param_we = 0, start = 0, enqueue = 0;
    logic [10:0] imem_waddr = 0;
    logic [63:0] imem_wdata = 0;
    logic [7:0]  param_waddr = 0, param_wdata = 0;
    logic [31:0] code_words = 0;
    logic [15:0] ntid_x = 128;
    logic [3:0]  sid = 0;
    logic [6:0]  wb = 0;
    logic [16:0] rb = 0, mb = 0;
    logic [31:0] stride = STRIDE;
    logic [15:0] occupied = 0;
    logic [31:0] ctaid_x = 0, nctaid_x = 1, smem_bytes = 0;
    int          lat_min = 4, lat_max = 4;
    logic        mrestart = 0;
    localparam int MSEED = 1;

    // ---------------------------------------------------------------- two cores
    logic        busy_a, done_a, busy_b, done_b;
    logic [7:0]  err_a, err_b;
    logic [31:0] err_pc_a, err_pc_b, ic_a, ic_b, cc_a, cc_b;
    logic        rq_a, we_a, ak_a, rq_b, we_b, ak_b, lo_a, lo_b, at_a, at_b;
    logic [63:0] ad_a, ad_b;
    logic [31:0] wd_a, wd_b, rd_a, rd_b, acp_a, acp_b;
    logic [3:0]  be_a, be_b, acm_a, acm_b;

`define CORE_PORTS(S) \
        .clk, .rst_n, .imem_we, .imem_waddr, .imem_wdata, .param_we, .param_waddr, .param_wdata, \
        .enqueue, .sid, .wb, .rb, .mb, .stride, .occupied, \
        .start, .code_words, .entry_pc(32'd0), .ntid_x, .ntid_y(16'd1), .ntid_z(16'd1), \
        .sm_id(4'(SMID)), .ctaid_x, .ctaid_y(32'd0), .ctaid_z(32'd0), .nctaid_x, .nctaid_y(32'd1), .nctaid_z(32'd1), \
        .smem_bytes, .busy(busy_``S), .done(done_``S), .err(err_``S), .err_pc(err_pc_``S), \
        .gmem_local(lo_``S), .gmem_atom(at_``S), .acmd(acm_``S), .acomp(acp_``S), \
        .gmem_req(rq_``S), .gmem_we(we_``S), .gmem_addr(ad_``S), .gmem_wdata(wd_``S), .gmem_be(be_``S), \
        .inst_count(ic_``S), .cycle_count(cc_``S)

    nsm_full #(.ASYNC_GLD(1)) dut_a (`CORE_PORTS(a), .gmem_ack(ak_a), .gmem_rdata(rd_a));
    nsm_full #(.ASYNC_GLD(0)) dut_b (`CORE_PORTS(b), .gmem_ack(ak_b), .gmem_rdata(rd_b));
    gmem_model_g #(.SEED(MSEED)) ma (.clk, .rst_n, .restart(mrestart), .req(rq_a), .we(we_a), .addr(ad_a),
        .wdata(wd_a), .be(be_a), .local_i(lo_a), .atom_i(at_a), .acmd_i(acm_a), .acomp_i(acp_a),
        .ack(ak_a), .rdata(rd_a), .lat_min, .lat_max);
    gmem_model_g #(.SEED(MSEED)) mb_m (.clk, .rst_n, .restart(mrestart), .req(rq_b), .we(we_b), .addr(ad_b),
        .wdata(wd_b), .be(be_b), .local_i(lo_b), .atom_i(at_b), .acmd_i(acm_b), .acomp_i(acp_b),
        .ack(ak_b), .rdata(rd_b), .lat_min, .lat_max);

`ifdef LOCKSTEP_REF
    logic        busy_r, done_r, rq_r, we_r, lo_r, at_r;
    logic [7:0]  err_r;
    logic [31:0] err_pc_r, ic_r, cc_r, wd_r, acp_r;
    logic [63:0] ad_r;
    logic [3:0]  be_r, acm_r;
    longint      lock_cycles = 0;
    nsm_full_ref dut_r (`CORE_PORTS(r), .gmem_ack(ak_b), .gmem_rdata(rd_b));
    always @(negedge clk) if (rst_n) begin
        if ({busy_r, done_r, err_r, err_pc_r, rq_r, we_r, ad_r, wd_r, be_r, lo_r, at_r, acm_r, acp_r, ic_r, cc_r} !==
            {busy_b, done_b, err_b, err_pc_b, rq_b, we_b, ad_b, wd_b, be_b, lo_b, at_b, acm_b, acp_b, ic_b, cc_b})
            $fatal(1, "LOCKSTEP: ASYNC_GLD=0 core differs from pristine core_grid at %0t (req %b/%b addr %h/%h ic %0d/%0d cc %0d/%0d)",
                   $time, rq_b, rq_r, ad_b, ad_r, ic_b, ic_r, cc_b, cc_r);
        lock_cycles++;
    end
`endif

    // ---------------------------------------------------------------- monitors (dut_a, at negedge)
    // dut state encodings (state_t / async_t of core_grid_async)
    localparam int ST_IDLE = 0, ST_SCHED = 2, ST_ISSUE = 5, ST_EXEC = 9, ST_WB = 11;
    localparam int AS_ACC = 2;
    localparam logic [6:0] OPC_MEMBAR = 7'h56;
    function automatic bit is_alu(input logic [6:0] o);
        is_alu = o inside {7'h01, 7'h02, 7'h10, 7'h13, 7'h14, 7'h16, 7'h18, 7'h19,
                           7'h30, 7'h31, 7'h32, 7'h33, 7'h34};
    endfunction
    function automatic bit is_ldop(input logic [6:0] o);
        is_ldop = o inside {7'h60, 7'h62, 7'h66};
    endfunction
    int cyc;
    int ovl_same, ovl_other, ovl_bus, max_wait_grants, fails, race_hits;
    int wait_grants [NWARPS];
    logic [NWARPS-1:0] waiting;
    int alu_wb_other, ex_cyc, ex_w, ex_r, ex_own;
    logic [6:0]  ex_op;
    logic [31:0] ex_lanes;
    logic [63:0] ex_addr;
    int cap_n, cap_flat, flat_fallback;
    logic [NWARPS-1:0] ld_open, ld_rz;         // TB shadow: warp has a captured, unretired load (valid this cycle)
    int last_ack [NWARPS];
    bit mb_v, mb_pend;
    int mb_w;
    logic [31:0] mb_pc;
    int mb_first [NWARPS];
    bit mb_first_pend [NWARPS], mb_first_rz [NWARPS];
    int membar_held, membar_held_rz, membar_bad, membar_wait_max, membar_wait_rz_max, membar_past_other;
    logic [NWARPS-1:0] p_bar, p_open;
    int  p_st, p_busy_cta;
    bit  p_full [16];
    int  full_since [16];
    int  bar_rel, bar_rel_other, bar_hold, bar_bad, bar_wait_max;
    always @(negedge clk) begin
        cyc++;
        if (rst_n) begin
            // ---- single RF port: the async writeback never shares a cycle with the main
            //      pipeline's bank reads (S_RD row mux) or writes (S_CLR, S_WB)
            if (dut_a.a_wb_go && (int'(dut_a.st) == 1 || int'(dut_a.st) == 8 || int'(dut_a.st) == ST_WB))
                $fatal(1, "FAIL async RF writeback in main-pipeline state %0d at cycle %0d", int'(dut_a.st), cyc);
            // ---- ALU result written by another warp while a load waits for its ack
            if (int'(dut_a.st) == ST_WB && dut_a.rf_en && dut_a.rf_we && dut_a.rf_lane_we != 0 &&
                is_alu(dut_a.op) && dut_a.fd != 8'd255 &&
                int'(dut_a.as) == AS_ACC && rq_a && !we_a && !ak_a && dut_a.cw != dut_a.a_w) begin
                if (alu_wb_other == 0) begin
                    ex_cyc = cyc; ex_w = int'(dut_a.cw); ex_r = int'(dut_a.fd) + int'(dut_a.wj);
                    ex_own = int'(dut_a.a_w); ex_op = dut_a.op; ex_lanes = dut_a.rf_lane_we; ex_addr = ad_a;
                end
                alu_wb_other++;
            end
            // ---- MEMBAR seen in S_ISSUE last cycle: retired (w_pc advanced) or held
            if (mb_v) begin
                if (dut_a.w_pc[mb_w] == mb_pc + 32'd8) begin
                    int wt; wt = (cyc - 1) - mb_first[mb_w];
                    if (mb_pend) begin
                        membar_bad++;
                        $display("  FAIL MEMBAR of warp %0d retired at %0d with its %s load outstanding",
                                 mb_w, cyc - 1, ld_rz[mb_w] ? "RZ" : "Rn");
                    end
                    if (mb_first_pend[mb_w]) begin
                        if (!(cyc - 1 > last_ack[mb_w])) begin
                            membar_bad++;
                            $display("  FAIL MEMBAR of warp %0d retired at %0d, last ack of its load at %0d",
                                     mb_w, cyc - 1, last_ack[mb_w]);
                        end
                        if (wt > membar_wait_max) membar_wait_max = wt;
                        if (mb_first_rz[mb_w] && wt > membar_wait_rz_max) membar_wait_rz_max = wt;
                    end
                    mb_first[mb_w] = -1;
                end else if (mb_pend) begin
                    membar_held++;
                    if (ld_rz[mb_w]) membar_held_rz++;
                end else begin
                    membar_bad++;
                    $display("  FAIL MEMBAR of warp %0d held at %0d without an own outstanding load", mb_w, cyc - 1);
                end
            end
            mb_v = 1'b0;
            if (int'(dut_a.st) == ST_ISSUE && dut_a.op == OPC_MEMBAR && dut_a.iss_em != 0) begin
                mb_v = 1'b1; mb_w = int'(dut_a.cw); mb_pc = dut_a.cpc; mb_pend = ld_open[mb_w];
                if (mb_first[mb_w] < 0) begin
                    mb_first[mb_w] = cyc; mb_first_pend[mb_w] = ld_open[mb_w]; mb_first_rz[mb_w] = ld_rz[mb_w];
                end
                if (!ld_open[mb_w] && dut_a.a_busy) membar_past_other++;
            end
            // ---- BAR.SYNC: a warp released (w_bar 1 -> 0 out of S_SCHED) must find
            //      no open load of any warp of its CTA in the deciding cycle
            if (p_st == ST_SCHED) begin
                logic [NWARPS-1:0] relw;
                relw = p_bar & ~dut_a.w_bar;
                if (relw != 0) begin
                    int c; c = -1;
                    for (int i = 0; i < NWARPS; i++) if (relw[i]) begin
                        c = int'(dut_a.owner[i]);
                        for (int j = 0; j < NWARPS; j++)
                            if (p_open[j] && int'(dut_a.owner[j]) == c) begin
                                bar_bad++;
                                $display("  FAIL BAR.SYNC of CTA %0d released at %0d with warp %0d's async load open", c, cyc - 1, j);
                            end
                    end
                    bar_rel++;
                    if (p_busy_cta >= 0 && p_busy_cta != c) bar_rel_other++;
                    if (c >= 0 && (cyc - 1) - full_since[c] > bar_wait_max) bar_wait_max = (cyc - 1) - full_since[c];
                end
            end
            begin
                bit full [16];
                for (int c = 0; c < 16; c++) full[c] = 0;
                if (int'(dut_a.st) == ST_SCHED)
                    for (int i = 0; i < NWARPS; i++) if (dut_a.unblock[i]) full[dut_a.owner[i]] = 1;
                for (int c = 0; c < 16; c++) begin
                    if (full[c] && !p_full[c]) full_since[c] = cyc;
                    p_full[c] = full[c];
                end
                if (int'(dut_a.st) == ST_SCHED && (dut_a.unblock & dut_a.bar_hold) != 0) bar_hold++;
            end
            p_st = int'(dut_a.st); p_bar = dut_a.w_bar; p_open = ld_open;
            p_busy_cta = dut_a.a_busy ? int'(dut_a.owner[dut_a.a_w]) : -1;
            // ---- issue overlap / fairness / races
            if (int'(dut_a.st) == ST_ISSUE && dut_a.a_busy && !dut_a.iss_hz && !(dut_a.iss_gmem && !dut_a.unit_ok)) begin
                if (dut_a.cw == dut_a.a_w) ovl_same++; else ovl_other++;
                if (rq_a) ovl_bus++;
            end
            if (dut_a.a_retire && dut_a.iss_hz && int'(dut_a.st) == ST_ISSUE) race_hits++;
            for (int w = 0; w < NWARPS; w++) begin
                if (dut_a.w_uwait[w]) waiting[w] = 1'b1;
                if (dut_a.iss_claim) begin
                    if (int'(dut_a.cw) == w) begin waiting[w] = 1'b0; wait_grants[w] = 0; end
                    else if (waiting[w]) begin
                        wait_grants[w]++;
                        if (wait_grants[w] > max_wait_grants) max_wait_grants = wait_grants[w];
                    end
                end
            end
            if (int'(dut_a.st) == ST_EXEC && dut_a.flat_op && is_ldop(dut_a.op) && !dut_a.a_cap) flat_fallback++;
            // ---- shadow of outstanding loads (valid from the next cycle)
            if (int'(dut_a.as) == AS_ACC && ak_a) last_ack[dut_a.a_w] = cyc;
            if (dut_a.a_retire) ld_open[dut_a.a_w] = 1'b0;
            if (dut_a.a_cap) begin
                ld_open[dut_a.cw] = 1'b1; ld_rz[dut_a.cw] = (dut_a.fd == 8'd255);
                cap_n++; if (dut_a.flat_op) cap_flat++;
            end
        end
    end

    // ---------------------------------------------------------------- assembler
    logic [63:0] prog [0:2047];
    int          pc;
    logic [63:0] gbits;
    localparam int SP_G = 0, SP_S = 1, SP_L = 2, SP_F = 4;
    localparam int RZ = 255;
    int lab [string];
    int fix_at [$];
    string fix_l [$];
    task automatic begin_prog(); pc = 0; gbits = '0; lab.delete(); fix_at.delete(); fix_l.delete(); endtask
    task automatic emit(input logic [63:0] i); prog[pc] = i | gbits; pc++; gbits = '0; endtask
    task automatic guard(input int p, input bit neg); gbits = {7'd0, 1'b1, neg, 3'(p), 52'd0}; endtask
    function automatic logic [63:0] rf(input int op, fd, fa, fc, fx, input int low = 0);
        rf = {7'(op), 1'b0, 1'b0, 3'd0, 4'd0, 8'(fd), 8'(fa), 8'(fc), 8'(fx), 16'(low)};
    endfunction
    task automatic NOP();                          emit(rf('h00, 0, 0, 0, 0)); endtask
    task automatic S2R(input int d, sr);           emit(rf('h03, d, 0, 0, sr)); endtask
    task automatic MOVI(input int d, input logic [31:0] v);
        emit({7'h02, 5'd0, 4'd0, 8'(d), v, 8'd0}); endtask
    task automatic IADD(input int d, a, c);        emit(rf('h10, d, a, c, 0)); endtask
    task automatic ISUB(input int d, a, c);        emit(rf('h14, d, a, c, 0)); endtask
    task automatic IMUL(input int d, a, c);        emit(rf('h13, d, a, c, 0)); endtask
    task automatic SHL (input int d, a, c);        emit(rf('h18, d, a, c, 0)); endtask
    task automatic ANDI(input int d, a, imm8);     emit(rf('h16, d, a, imm8, 4)); endtask
    // SETP code: 0 eq 1 ne 2 lt 3 le 5 ge 7 >=u ; typ 0 signed, 1 unsigned
    task automatic SETP(input int p, a, c, code, typ); emit(rf('h40, p, a, c, (typ << 4) | code, 'h0300)); endtask
    // MI-format memory op: [A(:A+1)] + simm16, width code w (4 32b, 6 64b, 1 s8, 2 u16, 3 s16), space sp
    task automatic MEMI(input int op, d, a, w, off, input int sp = SP_G);
        emit({7'(op), 5'd0, 4'd0, 8'(d), 8'(a), 1'b0, 4'(w), 3'(sp), 8'd0, 16'(off)}); endtask
    task automatic LD   (input int d, a, w, off, input int sp = SP_G); MEMI('h60, d, a, w, off, sp); endtask
    task automatic LD128(input int d, a, off);     MEMI('h66, d, a, 0, off); endtask
    task automatic ST   (input int d, a, off, input int sp = SP_G); MEMI('h61, d, a, 4, off, sp); endtask
    task automatic ST128(input int d, a, off);     MEMI('h67, d, a, 0, off); endtask
    task automatic LD128R(input int d, a, c);      emit(rf('h66, d, a, c, 8'h80 | SP_G)); endtask
    // atomics: [R(a)] (32-bit address), operand R(c), CAS compare R(cmp); cmd per mem_pkg::atomic32
    localparam int A_EXCH = 0, A_ADD = 1, A_MIN = 2, A_CAS = 8, A_XOR = 11;
    task automatic ATOM(input int d, a, c, cmd, cmp, sp);
        emit({7'h63, 5'd0, 4'd0, 8'(d), 8'(a), 8'(c), 1'b0, 4'd4, 3'(sp), 4'd0, 4'(cmd), 8'(cmp)}); endtask
    task automatic RED(input int a, c, cmd, sp);
        emit({7'h64, 5'd0, 4'd0, 8'(RZ), 8'(a), 8'(c), 1'b0, 4'd4, 3'(sp), 4'd0, 4'(cmd), 8'd0}); endtask
    task automatic BRA(input int rel);             emit({7'h50, 5'd0, 4'd0, 26'(rel), 6'd0, 16'd0}); endtask
    task automatic L(input string n);              lab[n] = pc; endtask
    task automatic BRAL(input string n);           fix_at.push_back(pc); fix_l.push_back(n); BRA(0); endtask
    task automatic SSYL(input string n);           // push reconvergence point n
        fix_at.push_back(pc); fix_l.push_back(n); emit({7'h54, 5'd0, 4'd0, 26'd0, 6'd0, 16'd0}); endtask
    task automatic BAR();                          emit(rf('h55, 0, 0, 0, 0)); endtask
    task automatic MEMBAR();                       emit(rf('h56, 0, 0, 0, 0)); endtask
    task automatic EXIT();                         emit(rf('h57, 0, 0, 0, 0)); endtask
    task automatic end_prog();
        foreach (fix_at[i]) begin
            if (!lab.exists(fix_l[i])) $fatal(1, "assembler: undefined label %s", fix_l[i]);
            prog[fix_at[i]][47:22] = 26'(lab[fix_l[i]] - fix_at[i]);
        end
    endtask
    // R0 = global thread id = ctaid.x * ntid.x + tid.x (R30, R31 scratch)
    task automatic prologue();
        begin_prog(); S2R(30, 8); S2R(31, 11); IMUL(30, 30, 31); S2R(0, 0); IADD(0, 0, 30);
    endtask

    // ---------------------------------------------------------------- memory helpers
    function automatic logic [31:0] h(input int wi);
        h = 32'(wi) * 32'h9E37_79B1 + 32'h0123_4567;
    endfunction
    function automatic logic [7:0] hb(input int ba);
        logic [31:0] w; w = h(ba >> 2); hb = w[8*(ba & 3) +: 8];
    endfunction
    task automatic mem_init();
        for (int i = 0; i < 65536; i++) begin ma.mem[i] = h(i); mb_m.mem[i] = h(i); end
        ma.lmem.delete(); mb_m.lmem.delete();
    endtask
    task automatic mset(input int ba, input logic [31:0] v); ma.mem[ba >> 2] = v; mb_m.mem[ba >> 2] = v; endtask
    task automatic chk(input string what, input int t, input logic [31:0] got, exp);
        if (got !== exp) begin
            fails++;
            if (fails < 20) $display("  FAIL %s t=%0d got %h exp %h", what, t, got, exp);
        end
    endtask
    function automatic logic [31:0] mw(input int ba); mw = ma.mem[ba >> 2]; endfunction

    // ---------------------------------------------------------------- run control
    task automatic load_prog();
        end_prog();
        @(negedge clk);
        for (int i = 0; i < pc; i++) begin
            imem_we = 1; imem_waddr = 11'(i); imem_wdata = prog[i]; @(negedge clk);
        end
        imem_we = 0; code_words = 32'(pc);
    endtask
    function automatic int exp_first_lat();
        logic [31:0] s0; s0 = 32'(MSEED) * 32'h9E3779B9 + 32'd1;
        exp_first_lat = lat_min + int'(s0 % 32'(lat_max - lat_min + 1));
    endfunction
    task automatic mon_clear();
        ovl_same = 0; ovl_other = 0; ovl_bus = 0; max_wait_grants = 0; waiting = '0;
        for (int w = 0; w < NWARPS; w++) begin
            wait_grants[w] = 0; last_ack[w] = -1; mb_first[w] = -1; mb_first_pend[w] = 0; mb_first_rz[w] = 0;
        end
        alu_wb_other = 0; cap_n = 0; cap_flat = 0; flat_fallback = 0;
        ld_open = '0; ld_rz = '0; mb_v = 0;
        membar_held = 0; membar_held_rz = 0; membar_bad = 0; membar_wait_max = 0; membar_wait_rz_max = 0;
        membar_past_other = 0;
        p_bar = '0; p_open = '0; p_st = ST_IDLE; p_busy_cta = -1;
        for (int c = 0; c < 16; c++) begin p_full[c] = 0; full_since[c] = 0; end
        bar_rel = 0; bar_rel_other = 0; bar_hold = 0; bar_bad = 0; bar_wait_max = 0;
    endtask
    // restart both memory models, enqueue ncta CTAs (ctaid k, warps k*nw.., smem k*smem), start
    task automatic launch(input int ncta, input int smem);
        int nw; nw = (int'(ntid_x) + 31) / 32;
        @(negedge clk); mrestart = 1; @(negedge clk); mrestart = 0;
        for (int k = 0; k < ncta; k++) begin
            sid = 4'(k); wb = 7'(k * nw); mb = 17'(k * smem); rb = '0; ctaid_x = 32'(k);
            enqueue = 1; @(negedge clk); enqueue = 0;
        end
        occupied = 16'((1 << ncta) - 1); nctaid_x = 32'(ncta); smem_bytes = 32'(smem);
        start = 1; @(negedge clk); start = 0;
    endtask
    bit quiet = 0;
    // expect_err: both cores must report this error code at the same pc; then the
    // transaction counts / latency sequences may differ (A aborts its load)
    task automatic run(input string name, input int nthreads, input int ncta, output int cyc_a, output int cyc_b,
                       input int smem = 1024, input int expect_err = 0, input int excl_lo = 0, input int excl_hi = 0);
        bit da, db; int t, live;
        ntid_x = 16'(nthreads);
        live = ((nthreads + 31) / 32) * ncta;
        mon_clear();
        launch(ncta, smem);
        da = 0; db = 0; t = 0;
        while (!(da && db) && t < 1000000) begin
            @(posedge clk); #1;
            if (done_a && !da) begin da = 1; cyc_a = int'(cc_a); end
            if (done_b && !db) begin db = 1; cyc_b = int'(cc_b); end
            t++;
        end
        if (!(da && db)) $fatal(1, "FAIL %s: timeout (done a=%0d b=%0d)", name, da, db);
        if (err_a != 8'(expect_err) || err_b != 8'(expect_err)) begin
            fails++; $display("  FAIL %s: err a=%0d@%h b=%0d@%h, expected %0d", name, err_a, err_pc_a, err_b, err_pc_b, expect_err);
        end
        if (expect_err != 0 && err_pc_a != err_pc_b) begin
            fails++; $display("  FAIL %s: err_pc a=%h b=%h", name, err_pc_a, err_pc_b);
        end
        @(negedge clk);
        if (rq_a || rq_b || busy_a || busy_b || dut_a.a_busy) begin fails++; $display("  FAIL %s: not quiet after done", name); end
        for (int i = 0; i < 65536; i++)
            if (ma.mem[i] !== mb_m.mem[i] && !(4 * i >= excl_lo && 4 * i < excl_hi)) begin
                fails++;
                if (fails < 20) $display("  FAIL %s: global memory A/B differ at byte %h: %h vs %h", name, 4 * i, ma.mem[i], mb_m.mem[i]);
            end
        if (ma.lmem.num() != mb_m.lmem.num()) begin fails++; $display("  FAIL %s: local memory footprint differs", name); end
        foreach (ma.lmem[k])
            if (!mb_m.lmem.exists(k) || ma.lmem[k] !== mb_m.lmem[k]) begin
                fails++; if (fails < 20) $display("  FAIL %s: local memory A/B differ at word %h", name, k);
            end
        // an aborted run stops after a different number of interleaved instructions
        if (expect_err == 0 && ic_a != ic_b) begin fails++; $display("  FAIL %s: inst_count differs %0d/%0d", name, ic_a, ic_b); end
        if (expect_err == 0) begin
            if (ma.n_rd != mb_m.n_rd || ma.n_wr != mb_m.n_wr || ma.n_at != mb_m.n_at || ma.n_loc != mb_m.n_loc) begin
                fails++; $display("  FAIL %s: transactions A rd/wr/at/loc %0d/%0d/%0d/%0d vs B %0d/%0d/%0d/%0d", name,
                                  ma.n_rd, ma.n_wr, ma.n_at, ma.n_loc, mb_m.n_rd, mb_m.n_wr, mb_m.n_at, mb_m.n_loc);
            end
            if (ma.n_acc != mb_m.n_acc || ma.lat_hash != mb_m.lat_hash || ma.first_lat != mb_m.first_lat) begin
                fails++; $display("  FAIL %s: memory latency sequences differ (n %0d/%0d first %0d/%0d hash %h/%h)",
                                  name, ma.n_acc, mb_m.n_acc, ma.first_lat, mb_m.first_lat, ma.lat_hash, mb_m.lat_hash);
            end
            if (ma.n_acc > 0 && ma.first_lat != exp_first_lat()) begin
                fails++; $display("  FAIL %s: first transaction latency %0d, PRNG draw %0d", name, ma.first_lat, exp_first_lat());
            end
        end
        if (!quiet) $display("  %-28s lat %0d..%0d  cycles async %0d blocking %0d (%.2fx)  inst %0d  gmem rd %0d wr %0d at %0d loc %0d  captured %0d",
                 name, lat_min, lat_max, cyc_a, cyc_b, real'(cyc_b) / real'(cyc_a), ic_a, ma.n_rd, ma.n_wr, ma.n_at, ma.n_loc, cap_n);
        if (!quiet) $display("  %-28s overlap: %0d same-warp / %0d other-warp issues during a pending load (%0d with request on bus); ALU WB by other warp during wait-for-ack %0d; MEMBAR held %0d (RZ %0d); BAR releases %0d (held %0d cyc, while other CTA's load %0d)",
                 "", ovl_same, ovl_other, ovl_bus, alu_wb_other, membar_held, membar_held_rz, bar_rel, bar_hold, bar_rel_other);
        if (max_wait_grants > live - 1) begin fails++; $display("  FAIL %s: unit grant unfair (%0d)", name, max_wait_grants); end
        if (membar_bad != 0) begin fails++; $display("  FAIL %s: %0d MEMBAR timing violations", name, membar_bad); end
        if (bar_bad != 0)    begin fails++; $display("  FAIL %s: %0d BAR.SYNC release violations", name, bar_bad); end
        if (ma.n_err != 0 || mb_m.n_err != 0) begin
            fails++; $display("  FAIL %s: bus protocol errors a=%0d b=%0d", name, ma.n_err, mb_m.n_err);
        end
        if (fails != 0) $fatal(1, "FAIL after %s: %0d failures", name, fails);
    endtask
    task automatic show_proof();
        $display("  proof: cycle %0d: warp %0d writes ALU result R%0d (op %02h, lanes %h) while warp %0d's load request at %h waits for ack",
                 ex_cyc, ex_w, ex_r, ex_op, ex_lanes, ex_own, ex_addr);
    endtask
    task automatic need(input bit ok, input string what);
        if (!ok) begin fails++; $fatal(1, "FAIL %s", what); end
    endtask

    // ---------------------------------------------------------------- programs
    localparam int IN_A = 'h1000, OUT_A = 'h2000, K = 12;
    task automatic prog_a();                   // LD128 + independent loop + use
        prologue();
        MOVI(1, 4); SHL(2, 0, 1);              // R2 = g*16
        MOVI(3, IN_A); IADD(4, 2, 3);          // R4 = &in[4 g]
        LD128(8, 4, 0);                        // R8..R11 (async)
        MOVI(22, K); MOVI(24, 1);
        IADD(20, 20, 0); ISUB(22, 22, 24); SETP(1, 22, RZ, 1, 1); guard(1, 0); BRA(-3);   // uniform loop
        IADD(12, 8, 9); IADD(13, 10, 11); IADD(14, 12, 13); IADD(14, 14, 20);
        MOVI(1, 2); SHL(16, 0, 1); MOVI(15, OUT_A); IADD(16, 16, 15);
        ST(14, 16, 0);
        EXIT();
    endtask
    task automatic check_a(input int n);
        for (int t = 0; t < 256; t++) begin
            logic [31:0] e;
            e = h(IN_A / 4 + 4 * t) + h(IN_A / 4 + 4 * t + 1) + h(IN_A / 4 + 4 * t + 2) + h(IN_A / 4 + 4 * t + 3)
                + 32'(t * K);
            chk("A out", t, mw(OUT_A + 4 * t), (t < n) ? e : h(OUT_A / 4 + t));
        end
    endtask

    localparam int IN_B = 'h3000, BYTES = 'h5000, OUT_B = 'h8000;
    task automatic prog_b();                   // hazards, masks, widths, RZ
        prologue(); S2R(1, 21);
        MOVI(2, 2); SHL(3, 0, 2);
        MOVI(4, IN_B); IADD(4, 4, 3);
        ANDI(6, 1, 1); SETP(0, 6, RZ, 0, 1);   // P0 = even lane
        MOVI(7, 32'hDEAD_BEEF);
        guard(0, 0); LD(7, 4, 4, 0);           // @P0 masked load
        IADD(8, 7, 0);                         // RAW right behind it
        LD(9, 4, 4, 4); MOVI(9, 32'h1234);     // WAW: the MOV must win
        LD(10, 4, 4, 8); IADD(4, 4, 3);        // WAR on the address register
        MOVI(11, BYTES); IADD(11, 11, 0);
        LD(12, 11, 1, 0);                      // s8
        IADD(13, 11, 0);
        LD(14, 13, 2, 1);                      // u16 at odd address (byte split)
        LD(15, 13, 3, 1);                      // s16
        MOVI(2, 3); SHL(18, 0, 2); MOVI(17, IN_B); IADD(18, 18, 17);   // R18 = IN_B + 8 g (R19 = 0)
        LD(20, 18, 6, 0);                      // 64-bit -> R20,R21
        LD(RZ, 18, 4, 0);                      // to RZ: bus access only
        MOVI(22, 16); LD128R(24, 18, 22);      // M format
        MOVI(28, 32'h5555_0000); MOVI(29, 32'h5555_0001); MOVI(30, 32'h5555_0002); MOVI(31, 32'h5555_0003);
        guard(0, 1); LD128(28, 18, 0);         // @!P0 LD128 (odd lanes)
        MOVI(2, 7); SHL(40, 0, 2); MOVI(42, OUT_B); IADD(40, 40, 42);
        ST(7, 40, 0); ST(8, 40, 4); ST(9, 40, 8); ST(10, 40, 12); ST(12, 40, 16); ST(14, 40, 20);
        ST(15, 40, 24); ST(20, 40, 28); ST(21, 40, 32);
        ST(24, 40, 40); ST(25, 40, 44); ST(26, 40, 48); ST(27, 40, 52);
        ST128(28, 40, 64);
        EXIT();
    endtask
    task automatic check_b();
        for (int t = 0; t < 128; t++) begin
            int o, b0, b1; logic [31:0] r7; logic [15:0] hw; logic [7:0] sb; bit even;
            o = OUT_B + 128 * t; even = ((t % 32) % 2) == 0;
            r7 = even ? h(IN_B / 4 + t) : 32'hDEAD_BEEF;
            b0 = BYTES + 2 * t + 1; b1 = b0 + 1;
            hw = {hb(b1), hb(b0)};
            chk("B r7 masked", t, mw(o + 0), r7);
            chk("B r8 raw",    t, mw(o + 4), r7 + 32'(t));
            chk("B r9 waw",    t, mw(o + 8), 32'h1234);
            chk("B r10 war",   t, mw(o + 12), h(IN_B / 4 + t + 2));
            sb = hb(BYTES + t);
            chk("B s8",        t, mw(o + 16), {{24{sb[7]}}, sb});
            chk("B u16",       t, mw(o + 20), {16'd0, hw});
            chk("B s16",       t, mw(o + 24), {{16{hw[15]}}, hw});
            chk("B ld64 lo",   t, mw(o + 28), h(IN_B / 4 + 2 * t));
            chk("B ld64 hi",   t, mw(o + 32), h(IN_B / 4 + 2 * t + 1));
            for (int k = 0; k < 4; k++) chk("B ld128 M", t, mw(o + 40 + 4 * k), h(IN_B / 4 + 2 * t + 4 + k));
            for (int k = 0; k < 4; k++)
                chk("B ld128 masked", t, mw(o + 64 + 4 * k), even ? (32'h5555_0000 + 32'(k)) : h(IN_B / 4 + 2 * t + k));
        end
    endtask

    localparam int XB = 'hC000, YB = 'hC200, OUT_C = 'hD000;
    task automatic prog_c();                   // memory ordering, MEMBAR, BAR, EXIT with pending load
        prologue(); MOVI(2, 2); SHL(3, 0, 2);
        MOVI(4, XB); IADD(4, 4, 3);
        LD(6, 4, 4, 0);
        MOVI(7, 100); IADD(7, 7, 0);
        ST(7, 4, 0);                           // same warp: store after a pending load
        MEMBAR();
        LD(8, 4, 4, 0);                        // reads back 100 + t
        MOVI(9, 32); IADD(10, 0, 9); ANDI(10, 10, 'h7F);
        SHL(11, 10, 2); MOVI(12, XB); IADD(12, 12, 11);
        MOVI(13, YB); IADD(13, 13, 3);
        MOVI(16, YB); IADD(16, 16, 11);
        LD(14, 13, 4, 0);                      // old Y[t], still pending across the barrier
        BAR();
        LD(15, 12, 4, 0);                      // other warp's store before the barrier
        MOVI(17, 7777); IADD(17, 17, 0);
        ST(17, 16, 0);                         // overwrites a location another warp is loading
        BAR();
        LD(18, 13, 4, 0);
        MOVI(2, 5); SHL(20, 0, 2); MOVI(21, OUT_C); IADD(20, 20, 21);
        ST(6, 20, 0); ST(8, 20, 4); ST(14, 20, 8); ST(15, 20, 12); ST(18, 20, 16);
        LD(22, 4, 4, 0);                       // left pending at EXIT
        EXIT();
    endtask
    task automatic check_c();
        for (int t = 0; t < 128; t++) begin
            int o; o = OUT_C + 32 * t;
            chk("C old X",       t, mw(o + 0), h(XB / 4 + t));
            chk("C X readback",  t, mw(o + 4), 32'(100 + t));
            chk("C old Y (WAR)", t, mw(o + 8), h(YB / 4 + t));
            chk("C X other",     t, mw(o + 12), 32'(100 + ((t + 32) & 127)));
            chk("C Y other",     t, mw(o + 16), 32'(7777 + ((t + 96) & 127)));
            chk("C X final",     t, mw(XB + 4 * t), 32'(100 + t));
        end
    endtask

    localparam int OUT_F = 'hE000, NIT = 6;
    task automatic prog_f();                   // every warp hammers the load unit
        prologue(); MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        MOVI(22, NIT); MOVI(24, 1);
        LD(6, 4, 4, 0); IADD(7, 7, 6); IADD(4, 4, 3); ISUB(22, 22, 24);
        SETP(1, 22, RZ, 1, 1); guard(1, 0); BRA(-5);
        MOVI(15, OUT_F); IADD(16, 3, 15); ST(7, 16, 0);
        EXIT();
    endtask
    task automatic check_f();
        for (int t = 0; t < 128; t++) begin
            logic [31:0] e; e = 0;
            for (int i = 0; i < NIT; i++) e += h(IN_A / 4 + t * (i + 1));
            chk("F sum", t, mw(OUT_F + 4 * t), e);
        end
    endtask

    localparam int OUT_G = 'hF000;
    task automatic prog_g(input int npad);
        prologue(); MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        LD(6, 4, 4, 0);
        for (int i = 0; i < npad; i++) IADD(9, 0, 0);
        IADD(7, 6, 6);
        MOVI(15, OUT_G); IADD(16, 3, 15); ST(7, 16, 0);
        EXIT();
    endtask

    task automatic prog_h(input int mul);      // loads + warp-dependent amount of ALU work
        prologue(); S2R(1, 22); MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        MOVI(22, NIT); MOVI(24, 1); MOVI(26, mul);
        LD(6, 4, 4, 0); IADD(7, 7, 6); IADD(4, 4, 3);
        IMUL(25, 1, 26);
        SETP(2, 25, RZ, 1, 1); guard(2, 1); BRA(3);
        ISUB(25, 25, 24); BRA(-3);
        ISUB(22, 22, 24); SETP(1, 22, RZ, 1, 1); guard(1, 0); BRA(-10);
        MOVI(15, OUT_F); IADD(16, 3, 15); ST(7, 16, 0);
        EXIT();
    endtask

    localparam int OUT_M = 'h9000;
    task automatic prog_m();                   // MEMBAR behind LD RZ, then behind LD Rn
        prologue(); MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        LD(RZ, 4, 4, 0);
        MEMBAR();
        MOVI(5, 77); IADD(5, 5, 0);
        LD(6, 4, 4, 4);
        MEMBAR();
        IADD(7, 6, 5);
        MOVI(15, OUT_M); IADD(16, 3, 15); ST(7, 16, 0);
        EXIT();
    endtask
    task automatic check_m(input int n);
        for (int t = 0; t < n; t++) chk("M out", t, mw(OUT_M + 4 * t), h(IN_A / 4 + t + 1) + 32'(77 + t));
    endtask

    localparam int OUT_S = 'hA000;
    task automatic prog_s();                   // BAR.SYNC with an async load outstanding (RZ, then Rn)
        prologue(); MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        LD(RZ, 4, 4, 0);
        BAR();
        LD(6, 4, 4, 8);
        BAR();
        IADD(7, 6, 0);
        MOVI(15, OUT_S); IADD(16, 3, 15); ST(7, 16, 0);
        EXIT();
    endtask
    task automatic check_s(input int n);
        for (int t = 0; t < n; t++) chk("S out", t, mw(OUT_S + 4 * t), h(IN_A / 4 + t + 2) + 32'(t));
    endtask
    // two CTAs: only CTA 1 loads before its barriers (uniform predicate on ctaid)
    task automatic prog_s2();
        prologue(); S2R(29, 8); SETP(2, 29, RZ, 1, 1);          // P2 = ctaid != 0
        MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        guard(2, 0); LD(RZ, 4, 4, 0);
        guard(2, 0); LD(6, 4, 4, 4);
        BAR();
        IADD(7, 6, 0);
        MOVI(15, OUT_S); IADD(16, 3, 15); ST(7, 16, 0);
        guard(2, 0); LD(8, 4, 4, 8);
        BAR();
        IADD(9, 8, RZ); ST(9, 16, 1024);
        EXIT();
    endtask
    task automatic check_s2(input int n);       // n threads per CTA, 2 CTAs
        for (int t = 0; t < 2 * n; t++) begin
            chk("S2 out", t, mw(OUT_S + 4 * t), ((t >= n) ? h(IN_A / 4 + t + 1) : 32'd0) + 32'(t));
            chk("S2 out2", t, mw(OUT_S + 1024 + 4 * t), (t >= n) ? h(IN_A / 4 + t + 2) : 32'd0);
        end
    endtask

    // ---- T10 divergence / reconvergence with async loads
    localparam int IN_D = 'h1000, OUT_D = 'h10000;
    task automatic prog_d();
        prologue(); S2R(1, 21);
        MOVI(2, 2); SHL(3, 0, 2);                       // R3 = 4 g
        MOVI(4, IN_D); IADD(4, 4, 3);                   // R4 = &in[g]
        MOVI(2, 5); SHL(40, 0, 2); MOVI(41, OUT_D); IADD(40, 40, 41);   // R40 = OUT_D + 32 g
        ANDI(6, 1, 1); SETP(0, 6, RZ, 0, 1);            // P0 = even lane
        ANDI(7, 1, 3);                                  // R7 = lane & 3
        MOVI(26, 16); SETP(4, 1, 26, 2, 1);             // P4 = lane < 16
        MOVI(26, 28); SETP(3, 1, 26, 7, 1);             // P3 = lane >= 28
        LD(10, 4, 4, 0);                                // pending across the divergence
        MOVI(11, 0); MOVI(12, 0); MOVI(14, 0); MOVI(15, 0);
        // if/else, both paths load and use the pre-divergence load
        SSYL("join1");
        guard(0, 0); BRAL("else1");
          LD(11, 4, 4, 4);                              // odd lanes: in[g+1]
          IADD(12, 10, 11);
          BRAL("join1");
        L("else1");
          LD(11, 4, 4, 8);                              // even lanes: in[g+2]
          ISUB(12, 11, 10);
        L("join1");
        IADD(13, 12, 0);
        // nested: lanes < 16 load, and their odd lanes load again
        SSYL("join2");
        guard(4, 1); BRAL("join2");
          LD(14, 4, 4, 20);
          SSYL("join3");
          guard(0, 0); BRAL("join3");
            LD(15, 4, 4, 24);
            IADD(14, 14, 15);
          L("join3");
          NOP();
        L("join2");
        NOP();
        // lane-varying trip count loop with a load in the body
        MOVI(20, 0); MOVI(24, 1); MOVI(25, 4); IADD(21, 7, RZ); IADD(22, 4, RZ);
        SSYL("lexit");
        L("loop");
          LD(23, 22, 4, 'h100);
          IADD(20, 20, 23);
          IADD(22, 22, 25);
          ISUB(21, 21, 24);
          SETP(1, 21, RZ, 5, 0);                        // R21 >= 0 (signed)
          guard(1, 0); BRAL("loop");
        L("lexit");
        NOP();
        ST(13, 40, 0); ST(20, 40, 4); ST(10, 40, 8); ST(14, 40, 20); ST(11, 40, 24);
        // lanes >= 28: load, use, store, load again and exit with it pending (partial EXIT)
        guard(3, 0); LD(27, 4, 4, 12);
        guard(3, 0); IADD(28, 27, 13);
        guard(3, 0); ST(28, 40, 12);
        guard(3, 0); LD(29, 4, 4, 16);
        guard(3, 0); EXIT();
        BAR();                                          // survivors only
        ST(12, 40, 16);
        EXIT();
    endtask
    task automatic check_d(input int n);
        for (int t = 0; t < n; t++) begin
            int l, o; bit even; logic [31:0] r10, r11, r12, r13, r20, r14;
            l = t % 32; o = OUT_D + 32 * t; even = (l % 2) == 0;
            r10 = h(IN_D / 4 + t);
            r11 = even ? h(IN_D / 4 + t + 2) : h(IN_D / 4 + t + 1);
            r12 = even ? r11 - r10 : r10 + r11;
            r13 = r12 + 32'(t);
            r20 = 0; for (int i = 0; i <= (l & 3); i++) r20 += h(IN_D / 4 + t + 64 + i);
            r14 = (l < 16) ? h(IN_D / 4 + t + 5) + (even ? 32'd0 : h(IN_D / 4 + t + 6)) : 32'd0;
            chk("D join1",  t, mw(o + 0), r13);
            chk("D loop",   t, mw(o + 4), r20);
            chk("D predv",  t, mw(o + 8), r10);
            chk("D exitln", t, mw(o + 12), (l >= 28) ? h(IN_D / 4 + t + 3) + r13 : h(o / 4 + 3));
            chk("D bar",    t, mw(o + 16), (l >= 28) ? h(o / 4 + 4) : r12);
            chk("D nested", t, mw(o + 20), r14);
            chk("D path",   t, mw(o + 24), r11);
        end
    endtask

    // ---- T11 atomics
    localparam int PRIV = 'h14000, SRC = 'h14400, CASB = 'h14800, PTRS = 'h14C00, PRIV2 = 'h15000,
                   PRIV4 = 'h15400, CNT = 'h15800, CNT2 = 'h15804, OUT_T = 'h16000, EXC_T = 'h1A000, EXC_TE = 'h1A800;
    task automatic prog_t();
        prologue(); S2R(1, 21);
        MOVI(2, 2); SHL(3, 0, 2);                       // R3 = 4 g
        MOVI(2, 6); SHL(40, 0, 2); MOVI(41, OUT_T); IADD(40, 40, 41);   // R40 = OUT_T + 64 g
        MOVI(4, PRIV); IADD(4, 4, 3);                   // &priv[g]
        MOVI(5, 10); IADD(5, 5, 0);                     // R5 = 10 + g
        MOVI(24, 1);
        // 1. ordering: async LD, ATOM.ADD, LD of the same word
        LD(6, 4, 4, 0);
        ATOM(7, 4, 5, A_ADD, 0, SP_G);
        LD(8, 4, 4, 0);
        // 2. global atomic operand from a pending load
        MOVI(9, SRC); IADD(9, 9, 3);
        LD(10, 9, 4, 0);
        ATOM(11, 4, 10, A_ADD, 0, SP_G);
        // 3. CAS, compare register (slot 4 = inst[7:0]) from a pending load
        MOVI(12, CASB); IADD(12, 12, 3);
        LD(13, 12, 4, 0);
        ANDI(14, 1, 1); SETP(0, 14, RZ, 0, 1);          // P0 = even lane
        guard(0, 1); IADD(13, 13, 5);                   // odd lanes: wrong compare value
        MOVI(15, 32'h5A5A_0000); IADD(15, 15, 0);
        ATOM(16, 12, 15, A_CAS, 13, SP_G);
        // 4. address register from a pending load
        MOVI(17, PTRS); IADD(17, 17, 3);
        LD(18, 17, 4, 0);
        ATOM(19, 18, 5, A_EXCH, 0, SP_G);
        // 5. WAW: atomic destination = pending load destination
        LD(20, 9, 4, 0);
        ATOM(20, 4, 5, A_ADD, 0, SP_G);
        // 6. shared atomics with operands from pending global loads (no unit drain: scoreboard only)
        S2R(42, 0); MOVI(2, 2); SHL(42, 42, 2); MOVI(43, 4); IADD(43, 43, 42);    // shared slot 4 + 4 tid
        LD(44, 9, 4, 0);
        ATOM(45, 43, 44, A_ADD, 0, SP_S);               // RAW on the operand
        LD(46, 9, 4, 0);
        ATOM(47, 43, 5, A_CAS, 46, SP_S);               // RAW on the CAS compare register
        LD(48, 43, 4, 0, SP_S);
        // 7. contended: shared counter (per CTA) and global counter, RED
        ATOM(49, RZ, 24, A_ADD, 0, SP_S);
        MOVI(51, CNT); ATOM(50, 51, 24, A_ADD, 0, SP_G);
        MOVI(52, CNT2); RED(52, 5, A_ADD, SP_G);
        // 8. predicated (even lanes) global XOR on a private word
        MOVI(54, PRIV4); IADD(54, 54, 3);
        MOVI(53, 0);
        guard(0, 0); ATOM(53, 54, 5, A_XOR, 0, SP_G);
        // 9. signed MIN on priv2 after the EXCH
        ATOM(55, 18, 24, A_MIN, 0, SP_G);
        BAR();
        LD(56, RZ, 4, 0, SP_S);                         // shared counter after everybody
        ST(6, 40, 0); ST(7, 40, 4); ST(8, 40, 8); ST(11, 40, 12); ST(16, 40, 16); ST(19, 40, 20);
        ST(20, 40, 24); ST(45, 40, 28); ST(47, 40, 32); ST(48, 40, 36); ST(56, 40, 40); ST(53, 40, 44);
        ST(55, 40, 48);
        MOVI(2, 3); SHL(57, 0, 2); MOVI(58, EXC_T); IADD(57, 57, 58);
        ST(49, 57, 0); ST(50, 57, 4);                   // order-dependent return values
        EXIT();
    endtask
    task automatic init_t(input int n);
        for (int t = 0; t < n; t++) mset(PTRS + 4 * t, 32'(PRIV2 + 4 * t));
        mset(CNT, 0); mset(CNT2, 0);
    endtask
    task automatic check_t(input int nthr, input int ncta);
        int n; logic [31:0] sum2; bit seen_g [512]; bit seen_s [2][512];
        n = nthr * ncta; sum2 = 0;
        for (int i = 0; i < 512; i++) begin seen_g[i] = 0; seen_s[0][i] = 0; seen_s[1][i] = 0; end
        for (int t = 0; t < n; t++) begin
            int o, l; bit even; logic [31:0] p0, p1, p2, p3, s, c0, a5, r49, r50;
            o = OUT_T + 64 * t; l = t % 32; even = (l % 2) == 0;
            a5 = 32'(10 + t);
            p0 = h(PRIV / 4 + t); p1 = mem_pkg::atomic32(A_ADD, p0, a5, 0);
            s  = h(SRC / 4 + t);  p2 = mem_pkg::atomic32(A_ADD, p1, s, 0);
            p3 = mem_pkg::atomic32(A_ADD, p2, a5, 0);
            c0 = h(CASB / 4 + t);
            chk("T ld old",      t, mw(o + 0), p0);
            chk("T atom old",    t, mw(o + 4), p0);
            chk("T ld new",      t, mw(o + 8), p1);
            chk("T atom opnd",   t, mw(o + 12), p1);
            chk("T cas old",     t, mw(o + 16), c0);
            chk("T exch old",    t, mw(o + 20), h(PRIV2 / 4 + t));
            chk("T waw",         t, mw(o + 24), p2);
            chk("T sh add old",  t, mw(o + 28), 32'd0);
            chk("T sh cas old",  t, mw(o + 32), s);
            chk("T sh final",    t, mw(o + 36), a5);
            chk("T sh counter",  t, mw(o + 40), 32'(nthr));
            chk("T masked xor",  t, mw(o + 44), even ? h(PRIV4 / 4 + t) : 32'd0);
            chk("T min old",     t, mw(o + 48), a5);
            chk("T priv final",  t, mw(PRIV + 4 * t), p3);
            chk("T cas final",   t, mw(CASB + 4 * t), even ? 32'h5A5A_0000 + 32'(t) : c0);
            chk("T priv2 final", t, mw(PRIV2 + 4 * t), mem_pkg::atomic32(A_MIN, a5, 32'd1, 0));
            chk("T priv4 final", t, mw(PRIV4 + 4 * t), even ? (h(PRIV4 / 4 + t) ^ a5) : h(PRIV4 / 4 + t));
            r49 = mw(EXC_T + 8 * t); r50 = mw(EXC_T + 8 * t + 4);
            if (r49 >= 32'(nthr) || seen_s[t / nthr][r49]) begin fails++; $display("  FAIL T shared counter return %0d t=%0d", r49, t); end
            else seen_s[t / nthr][r49] = 1;
            if (r50 >= 32'(n) || seen_g[r50]) begin fails++; $display("  FAIL T global counter return %0d t=%0d", r50, t); end
            else seen_g[r50] = 1;
            if (mb_m.mem[(EXC_T + 8 * t) / 4] >= 32'(nthr) || mb_m.mem[(EXC_T + 8 * t + 4) / 4] >= 32'(n)) begin
                fails++; $display("  FAIL T core B counter return out of range t=%0d", t);
            end
            sum2 += a5;
        end
        chk("T global counter", 0, mw(CNT), 32'(n));
        chk("T red sum",        0, mw(CNT2), sum2);
    endtask

    // ---- T12 local memory and generic (flat) loads
    localparam int OUT_L = 'h1C000;
    task automatic prog_l();
        prologue(); S2R(1, 21);
        MOVI(2, 2); SHL(3, 0, 2);
        MOVI(2, 5); SHL(40, 0, 2); MOVI(41, OUT_L); IADD(40, 40, 41);   // R40 = OUT_L + 32 g
        ANDI(13, 1, 1); SETP(0, 13, RZ, 0, 1);          // P0 = even lane
        MOVI(5, 32'h1111_0000); IADD(5, 5, 0);
        MOVI(4, 16);
        ST(5, 4, 0, SP_L);                              // local[16]
        MOVI(6, IN_A); IADD(6, 6, 3);
        LD(7, 6, 4, 0);                                 // async global
        LD(8, 4, 4, 0, SP_L);                           // local load: waits for the unit (bus)
        IADD(9, 7, 8);
        IADD(10, 6, RZ);                                // R10:R11 = generic &in[g] (R11 = 0)
        LD(12, 10, 4, 4, SP_F);                         // generic -> global, all lanes: async
        S2R(42, 0); MOVI(2, 2); SHL(42, 42, 2);         // 4 * tid in CTA
        ST(9, 42, 0, SP_S);                             // shared[4 tid] = R9
        S2R(14, 33); IADD(14, 14, 42);                  // R14:R15 = generic &shared[4 tid]
        LD(16, 14, 4, 0, SP_F);                         // generic -> shared: blocking fallback
        guard(0, 0); IADD(18, 10, RZ); guard(0, 0); IADD(19, 11, RZ);
        guard(0, 1); IADD(18, 14, RZ); guard(0, 1); IADD(19, 15, RZ);
        LD(20, 18, 4, 0, SP_F);                         // mixed global/shared lanes: fallback
        S2R(22, 34); IADD(22, 22, 4);                   // R22:R23 = generic &local[16]
        LD(24, 22, 4, 0, SP_F);                         // generic -> local: fallback
        LD(26, 10, 6, 8, SP_F);                         // generic 64-bit global: async (R26,R27)
        IADD(28, 27, 26);
        ST(9, 40, 0); ST(12, 40, 4); ST(16, 40, 8); ST(20, 40, 12); ST(24, 40, 16); ST(8, 40, 20); ST(28, 40, 24);
        EXIT();
    endtask
    task automatic check_l(input int n);
        for (int t = 0; t < n; t++) begin
            int o; bit even; logic [31:0] r8, r9;
            o = OUT_L + 32 * t; even = ((t % 32) % 2) == 0;
            r8 = 32'h1111_0000 + 32'(t); r9 = h(IN_A / 4 + t) + r8;
            chk("L sum",       t, mw(o + 0), r9);
            chk("L flat glb",  t, mw(o + 4), h(IN_A / 4 + t + 1));
            chk("L flat sh",   t, mw(o + 8), r9);
            chk("L flat mix",  t, mw(o + 12), even ? h(IN_A / 4 + t) : r9);
            chk("L flat loc",  t, mw(o + 16), r8);
            chk("L local",     t, mw(o + 20), r8);
            chk("L flat 64",   t, mw(o + 24), h(IN_A / 4 + t + 2) + h(IN_A / 4 + t + 3));
        end
    endtask

    // ---- T13 errors while a load is in flight
    task automatic prog_e1();                  // shared out of range right behind an async load
        prologue(); MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        LD(6, 4, 4, 0);
        MOVI(7, 32'h0010_0000);
        LD(8, 7, 4, 0, SP_S);                  // err 4
        IADD(9, 6, 8); ST(9, 4, 0);
        EXIT();
    endtask
    task automatic prog_e2();                  // explicit global 64-bit address out of range (fallback, err 6)
        prologue(); MOVI(2, 2); SHL(3, 0, 2); MOVI(4, IN_A); IADD(4, 4, 3);
        LD(6, 4, 4, 0);
        IADD(10, 4, RZ); MOVI(11, 2);          // R10:R11 = 0x2_xxxx_xxxx
        LD(12, 10, 6, 0);                      // err 6
        EXIT();
    endtask

    // ---------------------------------------------------------------- main
    int ca, cb;
    initial begin
        fails = 0; cyc = 0;
        repeat (3) @(negedge clk); rst_n = 1;

        $display("T1 overlap: LD128 + independent loop, fixed latency");
        mem_init(); prog_a(); load_prog();
        lat_min = 16; lat_max = 16; run("A lat16", 128, 1, ca, cb); check_a(128);
        need(cap_n > 0, "T1: no async capture");
        need(ovl_same > 0, "T1: no same-warp issue while its load was outstanding");
        need(alu_wb_other > 0, "T1: no ALU result written by another warp while a load waited for ack");
        show_proof();
        need(ca < cb, "T1: async not faster");

        $display("T2 overlap under backpressure: comb ack, random 0..24, partial CTA, 2 CTAs");
        mem_init(); lat_min = 0; lat_max = 0; run("A lat0", 128, 1, ca, cb); check_a(128);
        mem_init(); lat_min = 0; lat_max = 24; run("A lat0..24", 128, 1, ca, cb); check_a(128);
        need(alu_wb_other > 0, "T2: no ALU result written by another warp while a load waited for ack");
        show_proof();
        mem_init(); lat_min = 1; lat_max = 9; run("A partial CTA 100 thr", 100, 1, ca, cb); check_a(100);
        mem_init(); lat_min = 2; lat_max = 14; run("A 2 CTAs x 128", 128, 2, ca, cb); check_a(256);
        need(ca < cb, "T2: 2 CTAs: async not faster");

        $display("T3 hazards / masks / widths / RZ");
        mem_init(); prog_b(); load_prog();
        lat_min = 0; lat_max = 12; run("B lat0..12", 128, 1, ca, cb); check_b();
        mem_init(); lat_min = 7; lat_max = 7; run("B lat7", 128, 1, ca, cb); check_b();

        $display("T4 memory ordering, MEMBAR, BAR, EXIT with pending load");
        mem_init(); prog_c(); load_prog();
        lat_min = 0; lat_max = 20; run("C lat0..20", 128, 1, ca, cb); check_c();
        mem_init(); lat_min = 3; lat_max = 3; run("C lat3", 128, 1, ca, cb); check_c();

        $display("T5 unit contention / fairness");
        mem_init(); prog_f(); load_prog();
        lat_min = 2; lat_max = 11; run("F lat2..11", 128, 1, ca, cb); check_f();
        begin
            int mx; mx = 0;
            for (int mul = 0; mul < 4; mul++) begin
                prog_h(mul); load_prog();
                for (int l = 0; l < 8; l += 3) begin
                    mem_init(); lat_min = l; lat_max = l + mul; quiet = 1;
                    run($sformatf("H mul%0d lat%0d", mul, l), 128, 1, ca, cb); check_f();
                    if (max_wait_grants > mx) mx = max_wait_grants;
                end
            end
            quiet = 0;
            $display("  H x12 runs: max unit grants to others while waiting %0d (bound 3)", mx);
        end

        $display("T6 reset while a load is in flight, then rerun");
        mem_init(); prog_a(); load_prog();
        lat_min = 30; lat_max = 30;
        ntid_x = 16'd128; mon_clear(); launch(1, 1024);
        begin
            int t; t = 0;
            while (!(dut_a.a_busy && rq_a) && t < 20000) begin @(posedge clk); t++; end
            need(dut_a.a_busy && rq_a, "T6: async load never reached the bus");
        end
        repeat (5) @(posedge clk);
        #2 rst_n = 0; #1;
        need(!(rq_a || busy_a || dut_a.a_busy || rq_b || busy_b), "T6: outputs not idle in reset");
        repeat (3) @(negedge clk); rst_n = 1;
        mem_init(); lat_min = 0; lat_max = 13; run("A after reset", 128, 1, ca, cb); check_a(128);

        $display("T7 single warp: retire/replay same-cycle race sweep");
        race_hits = 0; quiet = 1;
        begin
            int f0, runs; f0 = fails; runs = 0;
            for (int npad = 0; npad < 4; npad++) begin
                prog_g(npad); load_prog();
                for (int nt = 1; nt <= 4; nt++) for (int l = 0; l < 4; l++) begin
                    mem_init(); lat_min = l; lat_max = l; run($sformatf("G pad%0d thr%0d lat%0d", npad, nt, l), nt, 1, ca, cb);
                    for (int t = 0; t < nt; t++) chk("G dep", t, mw(OUT_G + 4 * t), 2 * h(IN_A / 4 + t));
                    runs++;
                end
            end
            $display("  T7: %0d runs, %0d failures, %0d same-cycle retire/replay events", runs, fails - f0, race_hits);
            need(race_hits > 0, "T7 did not exercise the race");
        end
        quiet = 0;

        $display("T8 MEMBAR waits for the issuing warp's own pending global load, RZ included");
        mem_init(); prog_m(); load_prog();
        lat_min = 40; lat_max = 40; run("M 1 warp lat40", 32, 1, ca, cb); check_m(32);
        need(membar_held_rz > 0, "T8: MEMBAR behind LD RZ was never held");
        need(membar_wait_rz_max >= 32 * 40, $sformatf("T8: MEMBAR behind LD RZ waited only %0d cycles", membar_wait_rz_max));
        $display("  MEMBAR behind LD RZ held %0d cycles (>= %0d)", membar_wait_rz_max, 32 * 40);
        mem_init(); run("M 4 warps lat40", 128, 1, ca, cb); check_m(128);
        need(membar_past_other > 0, "T8: no MEMBAR issued while only another warp's load was outstanding");
        mem_init(); lat_min = 0; lat_max = 24; run("M 4 warps lat0..24", 128, 1, ca, cb); check_m(128);

        $display("T9 BAR.SYNC release waits until the CTA's async loads drain");
        mem_init(); prog_s(); load_prog();
        lat_min = 40; lat_max = 40; run("S 1 warp lat40", 32, 1, ca, cb); check_s(32);
        need(bar_rel == 2 && bar_hold > 0 && bar_wait_max >= 32 * 40,
             $sformatf("T9: releases %0d, held %0d cycles, max wait %0d", bar_rel, bar_hold, bar_wait_max));
        mem_init(); run("S 4 warps lat40", 128, 1, ca, cb); check_s(128);
        need(bar_rel == 2 && bar_hold > 0, "T9: 4 warps: barrier not held for the drain");
        mem_init(); lat_min = 0; lat_max = 24; run("S 4 warps lat0..24", 128, 1, ca, cb); check_s(128);
        mem_init(); prog_s2(); load_prog();
        lat_min = 20; lat_max = 20; run("S2 2 CTAs lat20", 64, 2, ca, cb); check_s2(64);
        need(bar_rel >= 4 && bar_hold > 0, "T9: 2 CTAs: CTA 1's barrier not held for its load");
        need(bar_rel_other > 0, "T9: 2 CTAs: no CTA released while the other CTA's load was in flight");
        mem_init(); lat_min = 0; lat_max = 30; run("S2 2 CTAs lat0..30", 128, 2, ca, cb); check_s2(128);

        $display("T10 divergence / reconvergence / partial EXIT with async loads");
        mem_init(); prog_d(); load_prog();
        lat_min = 6; lat_max = 6; run("D lat6", 128, 1, ca, cb); check_d(128);
        need(cap_n > 0 && ovl_same > 0, "T10: no overlap inside divergent code");
        mem_init(); lat_min = 0; lat_max = 17; run("D lat0..17 2 CTAs", 128, 2, ca, cb); check_d(256);
        mem_init(); lat_min = 0; lat_max = 0; run("D lat0 partial", 70, 1, ca, cb); check_d(70);

        $display("T11 atomics: global/shared, ordering vs async loads, scoreboard on atomic operands");
        mem_init(); prog_t(); load_prog();
        init_t(128); lat_min = 5; lat_max = 5; run("T lat5", 128, 1, ca, cb, 1024, 0, EXC_T, EXC_TE); check_t(128, 1);
        mem_init(); init_t(256); lat_min = 0; lat_max = 19; run("T lat0..19 2 CTAs", 128, 2, ca, cb, 1024, 0, EXC_T, EXC_TE); check_t(128, 2);
        mem_init(); init_t(96); lat_min = 0; lat_max = 0; run("T lat0 96 thr", 96, 1, ca, cb, 1024, 0, EXC_T, EXC_TE); check_t(96, 1);

        $display("T12 local memory and generic loads (captured / blocking fallback)");
        mem_init(); prog_l(); load_prog();
        lat_min = 4; lat_max = 9; run("L lat4..9", 128, 1, ca, cb); check_l(128);
        need(cap_flat == 2 * 4, $sformatf("T12: %0d generic-global loads captured, expected 8", cap_flat));
        need(flat_fallback == 3 * 4, $sformatf("T12: %0d generic loads fell back, expected 12", flat_fallback));
        mem_init(); lat_min = 0; lat_max = 15; run("L lat0..15 2 CTAs", 128, 2, ca, cb); check_l(256);

        $display("T13 errors with a load in flight");
        mem_init(); prog_e1(); load_prog();
        lat_min = 30; lat_max = 30; run("E1 shared OOR", 128, 1, ca, cb, 1024, 4);
        need(cap_n > 0, "T13: E1 load not captured");
        mem_init(); prog_e2(); load_prog();
        lat_min = 10; lat_max = 10; run("E2 global range", 128, 1, ca, cb, 1024, 6);

        if (ma.n_err != 0 || mb_m.n_err != 0) begin fails++; $display("FAIL bus protocol errors a=%0d b=%0d", ma.n_err, mb_m.n_err); end
`ifdef LOCKSTEP_REF
        $display("LOCKSTEP: ASYNC_GLD=0 matched the pristine core_grid.sv for %0d cycles", lock_cycles);
`endif
        if (fails != 0) $fatal(1, "TESTS FAILED: %0d", fails);
        $display("ALL TESTS PASSED");
        $finish;
    end
endmodule
