// fp32_fma.sv -- IEEE-754 binary32 fused multiply-add datapath for one lane.
// Used for FADD, FSUB, FMUL and FFMA with a single final rounding, matching
// ntsim v1.4.0 func_sim.cpp (host float ops under fesetround, subnormals kept).
//
//   op 0 FADD : a + c          op 2 FMUL : a * c
//   op 1 FSUB : a - c          op 3 FFMA : a * c + d
//   rm 0 RN-even, 1 RZ, 2 RD (toward -inf), 3 RU (toward +inf)   (= ins.m & 3)
//
// NaN results: an input NaN is returned quieted (first NaN of a, c, d in that
// order); an invalid operation (inf*0, inf-inf) returns 0xFFC00000, the x86
// default NaN (H20 is x86). ntsim's own NaN bits are host-dependent; the CNN
// never produces NaN.
//
// Combinational and synthesizable (Yosys / Verilator).
module fp32_fma #(
    parameter int NAN_STYLE = 0      // 0: x86 SSE rules (H20), 1: AArch64 rules (FPCR.DN=0)
) (
    input  logic [1:0]  op,
    input  logic [1:0]  rm,
    input  logic [31:0] a,
    input  logic [31:0] c,
    input  logic [31:0] d,
    output logic [31:0] y
);
    localparam int W = 101;          // exact-sum window: bits [100:0]

    // -------- operand selection: product x*m, addend z ----------------------
    logic [31:0] x, m, z;
    logic        has_z;              // FMUL has no addend at all
    always_comb begin
        x = a;
        m = c;
        z = d;
        has_z = 1'b1;
        case (op)
            2'd0: begin m = 32'h3F80_0000; z = c; end              // a*1 + c
            2'd1: begin m = 32'h3F80_0000; z = {~c[31], c[30:0]}; end // a*1 + (-c)
            2'd2: begin z = 32'h0; has_z = 1'b0; end
            default: ;
        endcase
    end

    // -------- unpack ---------------------------------------------------------
    wire        sx = x[31], sm = m[31], sz = z[31];
    wire [7:0]  ex = x[30:23], em = m[30:23], ez = z[30:23];
    wire [22:0] fx = x[22:0],  fm = m[22:0],  fz = z[22:0];
    wire x_inf = (ex == 8'hFF) && (fx == 0), x_nan = (ex == 8'hFF) && (fx != 0);
    wire m_inf = (em == 8'hFF) && (fm == 0), m_nan = (em == 8'hFF) && (fm != 0);
    wire z_inf = has_z && (ez == 8'hFF) && (fz == 0);
    wire z_nan = has_z && (ez == 8'hFF) && (fz != 0);
    wire x_zero = (ex == 0) && (fx == 0);
    wire m_zero = (em == 0) && (fm == 0);

    wire [23:0] mx = {ex != 0, fx};
    wire [23:0] mmv = {em != 0, fm};
    wire [23:0] mz = has_z ? {ez != 0, fz} : 24'd0;
    // effective (biased) exponents; subnormals use 1
    wire signed [10:0] exe = (ex == 0) ? 11'sd1 : $signed({3'b0, ex});
    wire signed [10:0] eme = (em == 0) ? 11'sd1 : $signed({3'b0, em});
    wire signed [10:0] eze = (ez == 0) ? 11'sd1 : $signed({3'b0, ez});

    wire sp = sx ^ sm;               // product sign
    wire [47:0] mp = mx * mmv;       // exact product significand

    // LSB weights (unbiased): product 2^(exe+eme-300), addend 2^(eze-150).
    // Window base = product LSB weight - 26, product sits at bits [73:26].
    // o = addend LSB position in window = (eze-150) - (exe+eme-300) + 26
    wire signed [12:0] o = $signed({{2{eze[10]}}, eze}) - $signed({{2{exe[10]}}, exe})
                         - $signed({{2{eme[10]}}, eme}) + 13'sd176;
    wire signed [12:0] base = $signed({{2{exe[10]}}, exe}) + $signed({{2{eme[10]}}, eme})
                            - 13'sd326;   // weight of window bit 0

    logic [W-1:0] P, Z;
    wire z_zero_m = (mz == 24'd0);   // addend zero or absent (FMUL)
    wire p_zero   = (mp == 48'd0);
    always_comb begin
        if (z_zero_m) begin
            P = {{(W-48){1'b0}}, mp} << 26;
            Z = '0;
        end else if (o > 13'sd76) begin
            // addend dominates: product is < 1/8 ulp(addend); keep it as sticky
            P = {{(W-1){1'b0}}, |mp};
            Z = {{(W-24){1'b0}}, mz} << 76;
        end else if (o < 13'sd0) begin
            // addend < 1/8 product LSB: keep it as sticky
            P = {{(W-48){1'b0}}, mp} << 26;
            Z = {{(W-1){1'b0}}, |mz};
        end else begin
            P = {{(W-48){1'b0}}, mp} << 26;
            Z = {{(W-24){1'b0}}, mz} << o[6:0];
        end
    end
    // base used for normalisation follows the case above
    wire signed [12:0] wbase = (!z_zero_m && o > 13'sd76) ? (base + o - 13'sd76) : base;

    // -------- exact signed sum ------------------------------------------------
    logic [W:0] sum_mag;
    logic       s_sign;
    always_comb begin
        if (sp == sz) begin
            sum_mag = {1'b0, P} + {1'b0, Z};
            s_sign  = sp;
        end else if (P >= Z) begin
            sum_mag = {1'b0, P} - {1'b0, Z};
            s_sign  = sp;
        end else begin
            sum_mag = {1'b0, Z} - {1'b0, P};
            s_sign  = sz;
        end
    end

    // leading-one position
    logic [7:0] L;
    always_comb begin
        L = 8'd0;
        for (int i = 0; i <= W; i++) if (sum_mag[i]) L = i[7:0];
    end

    // ulp position k = max(L-23, -149-wbase)
    wire signed [12:0] k_norm = $signed({5'b0, L}) - 13'sd23;
    wire signed [12:0] k_sub  = -13'sd149 - wbase;
    wire signed [12:0] k      = (k_norm > k_sub) ? k_norm : k_sub;

    // shift to 24-bit significand q with guard / sticky
    wire  [6:0]  kk = k[6:0];          // used only when 0 < k <= 102
    logic [24:0] q;
    logic        guard, sticky;
    logic [W:0]  rem;
    always_comb begin
        q = 25'd0; guard = 1'b0; sticky = 1'b0; rem = '0;
        if (k <= 13'sd0) begin
            q = 25'(sum_mag << (-k));        // exact (k >= -23 here)
        end else if (k > 13'sd102) begin
            sticky = |sum_mag;
        end else begin
            q = 25'(sum_mag >> kk);
            guard = sum_mag[kk - 7'd1];
            rem = sum_mag & ((({{W{1'b0}}, 1'b1}) << (kk - 7'd1)) - 1'b1);
            sticky = |rem;
        end
    end

    logic inc;
    always_comb begin
        case (rm)
            2'd0: inc = guard & (sticky | q[0]);
            2'd1: inc = 1'b0;
            2'd2: inc = (guard | sticky) & s_sign;
            default: inc = (guard | sticky) & ~s_sign;
        endcase
    end

    wire [24:0] qr = q + {24'd0, inc};
    // biased exponent of the ulp-aligned field: ef = k + wbase + 150
    wire signed [13:0] ef  = $signed({k[12], k}) + $signed({wbase[12], wbase}) + 14'sd150;
    // bits = ((ef-1) << 23) + qr   (handles subnormal and carry-out)
    wire signed [40:0] bits = ($signed({{27{ef[13]}}, ef}) - 41'sd1) * 41'sd8388608
                            + $signed({16'd0, qr});

    // overflow result per rounding mode
    logic [31:0] ovf;
    always_comb begin
        case (rm)
            2'd0: ovf = {s_sign, 31'h7F80_0000};
            2'd1: ovf = {s_sign, 31'h7F7F_FFFF};
            2'd2: ovf = s_sign ? 32'hFF80_0000 : 32'h7F7F_FFFF;
            default: ovf = s_sign ? 32'hFF7F_FFFF : 32'h7F80_0000;
        endcase
    end

    // -------- specials and final select -------------------------------------
    wire p_inf  = (x_inf & ~m_zero) | (m_inf & ~x_zero);
    wire p_inv  = (x_inf & m_zero) | (m_inf & x_zero);
    wire inv    = p_inv | (p_inf & z_inf & (sp != sz));
    wire zero_sign = (!has_z) ? sp : ((sp == sz) ? sp : (rm == 2'd2));
    // NaN operand order follows the instruction: a, c, then d
    wire a_nan = (a[30:23] == 8'hFF) && (a[22:0] != 0);
    wire c_nan = (c[30:23] == 8'hFF) && (c[22:0] != 0);
    wire d_nan = (op == 2'd3) && (d[30:23] == 8'hFF) && (d[22:0] != 0);

    // AArch64: signalling NaNs first, operand order (a, c) or for FFMA (d, a, c)
    wire a_snan = a_nan & ~a[22], c_snan = c_nan & ~c[22], d_snan = d_nan & ~d[22];
    wire a_qnan = a_nan &  a[22], c_qnan = c_nan &  c[22], d_qnan = d_nan &  d[22];
    always_comb begin
        if (NAN_STYLE == 1 && (a_nan || c_nan || d_nan)) begin
            if (op == 2'd3) begin
                if (d_qnan && !a_snan && !c_snan && p_inv) y = 32'h7FC0_0000;
                else if (d_snan)      y = d | 32'h0040_0000;
                else if (a_snan)      y = a | 32'h0040_0000;
                else if (c_snan)      y = c | 32'h0040_0000;
                else if (d_qnan)      y = d;
                else if (a_qnan)      y = a;
                else                  y = c;
            end else begin
                if (a_snan)           y = a | 32'h0040_0000;
                else if (c_snan)      y = c | 32'h0040_0000;
                else if (a_qnan)      y = a;
                else                  y = c;
            end
        end
        else if (op == 2'd3 && c_nan) y = c | 32'h0040_0000;
        else if (a_nan)               y = a | 32'h0040_0000;
        else if (c_nan)               y = c | 32'h0040_0000;
        else if (d_nan)               y = d | 32'h0040_0000;
        else if (inv)                 y = (NAN_STYLE == 1) ? 32'h7FC0_0000 : 32'hFFC0_0000;
        else if (p_inf)               y = {sp, 31'h7F80_0000};
        else if (z_inf)               y = {sz, 31'h7F80_0000};
        else if (p_zero && !z_zero_m) y = z;            // 0*m + z = z exactly
        else if (sum_mag == 0)        y = {zero_sign, 31'd0};
        else if (bits >= 41'sh7F80_0000) y = ovf;
        else                          y = {s_sign, bits[30:0]};
    end
    // x_nan/m_nan/z_nan are covered by a_nan/c_nan/d_nan (same bits)
    wire unused_ok = x_nan | m_nan | z_nan;
endmodule
