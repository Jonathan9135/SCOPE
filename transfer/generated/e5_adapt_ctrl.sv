// e5_adapt_ctrl.sv -- E5a cross-grid adaptive controller for the loader bonus budget B.
// Bit-exact twin of pace/e5a/phase_policy_adapt.py:AdaptCtrl (see its docstring for the rules).
// One sample per grid (CTA-set) end (s_v pulse); b_nxt is the B for the next grid, valid
// combinationally in the sample cycle (b_nxt = b when s_v = 0). Synthesizable, no division:
// multiplies by parameters only, 64-bit signed datapath (inputs < 2^32, factors < 2^16).
// The controller never acts inside a grid: the core latches B at start.
module e5_adapt_ctrl #(
    parameter int AD_BMAX = 4, AD_DEADBAND = 256, AD_HYST = 3, AD_TPAIRS = 2, AD_MARGIN = 64,
    parameter int AD_PICK_CYC = 16, AD_REPLAY_CYC = 16, AD_HORIZON = 64, AD_GRIDS = 0,
    parameter longint AD_TRIAL_COST = 0, AD_LOSS_BUDGET = 64'd1 << 20,
    parameter int AD_BACKOFF0 = 4, AD_BACKOFF_MAX = 256, AD_BSAFE = 0, AD_SIG_CHECK = 1
) (
    input  logic        clk, rst_n,
    input  logic        s_v,
    input  logic [31:0] s_cyc, s_sig, s_la, s_lc, s_missed, s_granted, s_breplay, s_drain,
    input  logic        s_err,
    output logic [2:0]  b,          // B of the grid now running / next to run
    output logic [2:0]  b_nxt,      // B after this sample
    output logic [2:0]  bs,         // stable B
    output logic [1:0]  trial,      // 0 none, 1 trial, 2 guard
    output logic        frozen,
    output logic [3:0]  event_o     // 0 none 1 phase 2 err 3 freeze 4 adopt 5 reject 6 rollback 7 keep 8 trial-up 9 trial-down
);
    typedef logic signed [63:0] s64;
    // state
    logic [2:0]  r_bprev, r_cand;
    logic [4:0]  r_tstep;
    logic [31:0] r_tc1;
    s64          r_tsum, r_loss;
    logic [7:0]  r_up, r_dn;
    logic [15:0] r_backoff, r_bo_len, r_n;
    logic [31:0] r_last_sig;
    logic        r_have_sig;
    // next state
    logic [2:0]  n_b, n_bs, n_bprev, n_cand;
    logic [1:0]  n_trial;
    logic [4:0]  n_tstep;
    logic [31:0] n_tc1, n_last_sig;
    s64          n_tsum, n_loss;
    logic [7:0]  n_up, n_dn;
    logic [15:0] n_backoff, n_bo_len, n_n;
    logic        n_have_sig, n_frozen;
    logic [3:0]  n_ev;

    function automatic logic [2:0] trial_b(input logic [4:0] step, input logic [2:0] bstab, input logic [2:0] cand);
        logic runs_old;
        runs_old = (step[0] == 1'b0) == (step[1] == 1'b0);   // pair = step>>1, first = !step[0]
        trial_b = runs_old ? bstab : cand;
    endfunction
    function automatic logic [15:0] dbl(input logic [15:0] x);
        dbl = (32'(x) * 2 > AD_BACKOFF_MAX) ? 16'(AD_BACKOFF_MAX) : 16'(32'(x) * 2);
    endfunction

    always_comb begin
        s64 H, gap, est, m1, m2, gain;
        logic seen, phase, up, down, win;
        n_b = b; n_bs = bs; n_bprev = r_bprev; n_cand = r_cand; n_trial = trial; n_tstep = r_tstep;
        n_tc1 = r_tc1; n_tsum = r_tsum; n_loss = r_loss; n_up = r_up; n_dn = r_dn; n_backoff = r_backoff;
        n_bo_len = r_bo_len; n_n = r_n; n_last_sig = r_last_sig; n_have_sig = r_have_sig; n_frozen = frozen;
        n_ev = 4'd0;
        H = 0; gap = 0; est = 0; m1 = 0; m2 = 0; gain = 0; seen = 0; phase = 0; up = 0; down = 0; win = 0;
        if (s_v) begin
            n_n = (r_n == 16'hFFFF) ? r_n : r_n + 16'd1;
            if (AD_GRIDS > 0) H = (s64'(AD_GRIDS) > s64'(n_n)) ? s64'(AD_GRIDS) - s64'(n_n) : 0;
            else              H = s64'(AD_HORIZON);
            phase = (AD_SIG_CHECK != 0) && r_have_sig && (s_sig != r_last_sig) && !s_err;
            if (s_err || phase) begin
                n_trial = 2'd0; n_tstep = '0; n_tsum = 0; n_up = '0; n_dn = '0;
                if (phase) begin
                    n_bs = 3'(AD_BSAFE); n_bprev = 3'(AD_BSAFE); n_backoff = '0; n_bo_len = 16'(AD_BACKOFF0);
                    n_last_sig = s_sig; n_ev = 4'd1;
                end else n_ev = 4'd2;
                n_b = n_bs;
            end else begin
                n_have_sig = 1'b1; n_last_sig = s_sig;
                seen = (s_la != 0) && (s_lc != 0);
                gap  = seen ? s64'({1'b0, s_la}) - s64'({1'b0, s_lc}) : 0;
                if (trial != 2'd0) begin
                    if (r_tstep[0] == 1'b0) n_tc1 = s_cyc;
                    else begin
                        gain = (r_tstep[1] == 1'b0) ? s64'({1'b0, r_tc1}) - s64'({1'b0, s_cyc})
                                                    : s64'({1'b0, s_cyc}) - s64'({1'b0, r_tc1});
                        n_tsum = r_tsum + gain;
                        if (gain < 0) n_loss = r_loss - gain;
                    end
                    n_tstep = r_tstep + 5'd1;
                    if (n_loss > s64'(AD_LOSS_BUDGET)) begin
                        n_frozen = 1'b1; n_trial = 2'd0; n_tstep = '0; n_tsum = 0; n_up = '0; n_dn = '0; n_ev = 4'd3;
                    end else if (n_tstep == 5'(2 * AD_TPAIRS)) begin
                        win = (n_tsum > s64'(AD_TPAIRS) * s64'(AD_MARGIN)) &&
                              (n_tsum * H > s64'(AD_TPAIRS) * s64'(AD_TRIAL_COST));
                        if (trial == 2'd1 && win) begin
                            n_bprev = bs; n_bs = r_cand; n_trial = 2'd2; n_cand = bs; n_bo_len = 16'(AD_BACKOFF0); n_ev = 4'd4;
                        end else if (trial == 2'd1) begin
                            n_trial = 2'd0; n_backoff = r_bo_len; n_bo_len = dbl(r_bo_len); n_ev = 4'd5;
                        end else begin
                            if (win) begin
                                n_bs = r_cand; n_backoff = r_bo_len; n_bo_len = dbl(r_bo_len); n_ev = 4'd6;
                            end else n_ev = 4'd7;
                            n_trial = 2'd0;
                        end
                        n_tstep = '0; n_tsum = 0; n_up = '0; n_dn = '0;
                    end
                end else begin
                    if (r_backoff != 0) n_backoff = r_backoff - 16'd1;
                    m1  = gap - s64'({1'b0, s_drain}) - s64'(AD_DEADBAND);
                    m2  = s64'({1'b0, s_missed}) * s64'(AD_PICK_CYC);
                    est = ((m1 < m2) ? m1 : m2) - s64'({1'b0, s_breplay}) * s64'(AD_REPLAY_CYC);
                    up  = seen && (32'(bs) < AD_BMAX) && (est > 0) &&
                          (est * H > s64'(AD_TRIAL_COST) + s64'(AD_TPAIRS) * s64'(AD_MARGIN));
                    down = seen && (bs > 0) &&
                           ((gap < -(s64'(AD_DEADBAND) + s64'({1'b0, s_granted}) * s64'(AD_PICK_CYC))) ||
                            (s64'({1'b0, s_breplay}) * 4 > s64'({1'b0, s_granted})));
                    n_up = up   ? ((r_up == 8'hFF) ? r_up : r_up + 8'd1) : 8'd0;
                    n_dn = down ? ((r_dn == 8'hFF) ? r_dn : r_dn + 8'd1) : 8'd0;
                    if (n_backoff == 0 && !frozen && (32'(n_dn) >= AD_HYST || 32'(n_up) >= AD_HYST)) begin
                        n_cand = (32'(n_dn) >= AD_HYST) ? bs - 3'd1 : bs + 3'd1;
                        n_ev   = (32'(n_dn) >= AD_HYST) ? 4'd9 : 4'd8;
                        n_trial = 2'd1; n_tstep = '0; n_tsum = 0; n_up = '0; n_dn = '0;
                    end
                end
                n_b = (n_trial != 2'd0) ? trial_b(n_tstep, n_bs, n_cand) : n_bs;
            end
        end
    end
    assign b_nxt = n_b;
    assign event_o = n_ev;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            b <= 3'(AD_BSAFE); bs <= 3'(AD_BSAFE); r_bprev <= 3'(AD_BSAFE); r_cand <= '0; trial <= '0;
            r_tstep <= '0; r_tc1 <= '0; r_tsum <= 0; r_loss <= 0; r_up <= '0; r_dn <= '0; r_backoff <= '0;
            r_bo_len <= 16'(AD_BACKOFF0); r_n <= '0; r_last_sig <= '0; r_have_sig <= 1'b0; frozen <= 1'b0;
        end else if (s_v) begin
            b <= n_b; bs <= n_bs; r_bprev <= n_bprev; r_cand <= n_cand; trial <= n_trial;
            r_tstep <= n_tstep; r_tc1 <= n_tc1; r_tsum <= n_tsum; r_loss <= n_loss; r_up <= n_up; r_dn <= n_dn;
            r_backoff <= n_backoff; r_bo_len <= n_bo_len; r_n <= n_n; r_last_sig <= n_last_sig;
            r_have_sig <= n_have_sig; frozen <= n_frozen;
        end
    end
`ifndef SYNTHESIS
    initial if (AD_BSAFE < 0 || AD_BSAFE > AD_BMAX || AD_BMAX > 4 || AD_TPAIRS < 1 || AD_TPAIRS > 15 ||
                AD_HYST < 1 || AD_HYST > 255 || AD_BACKOFF0 < 1 || AD_BACKOFF0 > AD_BACKOFF_MAX ||
                AD_BACKOFF_MAX > 65535 || AD_HORIZON < 0 || AD_HORIZON > 65535 || AD_GRIDS < 0 || AD_GRIDS > 65535)
        $fatal(1, "e5_adapt_ctrl: parameter out of range");
    always_ff @(posedge clk) if (rst_n && s_v && (32'(n_b) > AD_BMAX)) $fatal(1, "e5_adapt_ctrl: B out of range");
`endif
endmodule
