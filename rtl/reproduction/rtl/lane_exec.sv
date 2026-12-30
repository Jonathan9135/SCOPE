// lane_exec.sv -- one physical lane's execute stage (combinational).
// Integer, FP32 and compare semantics follow ntsim v1.4.0 func_sim.cpp / ntisa.hpp.
module lane_exec #(parameter int NAN_STYLE = 0) (
    input  logic [6:0]  op,
    input  logic [3:0]  m,
    input  logic [7:0]  x,
    input  logic [7:0]  cfield,      // raw c field (LOP immediate)
    input  logic [31:0] imm32,
    input  logic [31:0] va, va1, vc, vc1, vd,
    output logic [31:0] r0, r1,
    output logic        cmp          // SETP compare result
);
    // ---- FP32 ----
    logic [1:0] fop;
    always_comb begin
        case (op)
            7'h31:   fop = 2'd1;  // FSUB
            7'h32:   fop = 2'd2;  // FMUL
            7'h33:   fop = 2'd3;  // FFMA
            default: fop = 2'd0;  // FADD
        endcase
    end
    logic [31:0] fma_y, mm_y;
    fp32_fma #(.NAN_STYLE(NAN_STYLE)) u_fma (.op(fop), .rm(m[1:0]), .a(va), .c(vc), .d(vd), .y(fma_y));
    fp32_minmax u_mm  (.is_max(x[0]), .a(va), .c(vc), .y(mm_y));

    // ---- integer ----
    wire [63:0] a64 = {va1, va}, c64 = {vc1, vc};
    wire is64 = (x[2:0] == 3'd6);
    wire [63:0] add64 = a64 + c64;
    wire [63:0] sub64 = a64 - c64;
    wire        imul_signed = x[0];
    wire [2:0]  imul_mode   = x[5:3];
    wire signed [63:0] mul_s = $signed({{32{va[31]}}, va}) * $signed({{32{vc[31]}}, vc});
    wire        [63:0] mul_u = {32'd0, va} * {32'd0, vc};
    wire [63:0] mul = imul_signed ? mul_s : mul_u;
    wire [31:0] lop_c = x[2] ? {24'd0, cfield} : vc;

    // ---- compares (SETP) ----
    wire [3:0] code = x[3:0];
    wire [2:0] ctype = x[6:4];
    logic icmp, fcmp;
    always_comb begin
        // int_cmp: unsigned when type >= 1
        logic lt, eq;
        eq = (va == vc);
        lt = (ctype >= 3'd1) ? (va < vc) : ($signed(va) < $signed(vc));
        case (code)
            4'd0: icmp = eq;
            4'd1: icmp = !eq;
            4'd2: icmp = lt;
            4'd3: icmp = lt | eq;
            4'd4: icmp = !(lt | eq);
            4'd5: icmp = !lt;
            4'd6: icmp = va > vc;
            4'd7: icmp = va >= vc;
            4'd8: icmp = va < vc;
            4'd9: icmp = va <= vc;
            default: icmp = 1'b0;
        endcase
    end
    always_comb begin
        logic an, cn, any_nan, az, cz, flt, feq;
        an = (va[30:23] == 8'hFF) && (va[22:0] != 0);
        cn = (vc[30:23] == 8'hFF) && (vc[22:0] != 0);
        any_nan = an | cn;
        az = (va[30:0] == 0); cz = (vc[30:0] == 0);
        // ordered compare of non-NaN values (+0 == -0)
        feq = (va == vc) | (az & cz);
        if (az & cz)              flt = 1'b0;
        else if (va[31] != vc[31]) flt = va[31];
        else if (!va[31])          flt = va[30:0] < vc[30:0];
        else                       flt = va[30:0] > vc[30:0];
        case (code)
            4'd0, 4'd10: fcmp = !any_nan & feq;
            4'd1:  fcmp = any_nan | !feq;
            4'd2:  fcmp = !any_nan & flt;
            4'd3:  fcmp = !any_nan & (flt | feq);
            4'd4:  fcmp = !any_nan & !(flt | feq);
            4'd5:  fcmp = !any_nan & !flt;
            4'd11: fcmp = any_nan | !(flt | feq);
            4'd12: fcmp = any_nan | flt;
            4'd13: fcmp = any_nan | flt | feq;
            4'd14: fcmp = !any_nan;
            4'd15: fcmp = any_nan;
            default: fcmp = 1'b0;
        endcase
    end
    assign cmp = (ctype == 3'd2) ? fcmp : icmp;

    always_comb begin
        r0 = 32'd0; r1 = 32'd0;
        case (op)
            7'h01: r0 = va;                                           // MOV
            7'h02: begin r0 = imm32; r1 = {32{imm32[31]}}; end        // MOV32I
            7'h10: begin r0 = is64 ? add64[31:0] : va + vc; r1 = add64[63:32]; end
            7'h14: begin r0 = is64 ? sub64[31:0] : va - vc; r1 = sub64[63:32]; end
            7'h13: begin                                              // IMUL
                if (imul_mode == 3'd0)      r0 = mul[31:0];
                else if (imul_mode == 3'd2) begin r0 = mul[31:0]; r1 = mul[63:32]; end
                else                        r0 = mul[63:32];
            end
            7'h16: case (x[1:0])                                      // LOP
                       2'd0: r0 = va & lop_c;
                       2'd1: r0 = va | lop_c;
                       2'd2: r0 = va ^ lop_c;
                       default: r0 = va & ~lop_c;
                   endcase
            7'h18: r0 = va << vc[4:0];                                // SHL
            7'h19: r0 = va >> vc[4:0];                                // SHR
            7'h30, 7'h31, 7'h32, 7'h33: r0 = fma_y;
            7'h34: r0 = mm_y;
            default: ;
        endcase
    end
endmodule
