// fp32_minmax.sv -- FMNMX exactly as ntsim v1.4.0 func_sim.cpp:
//   any NaN -> 0x7FC00000; both zero -> a if a is +0, else c if c is +0, else a;
//   max = (a < c) ? c : a ;  min = (c < a) ? c : a   (equal -> a)
module fp32_minmax (
    input  logic        is_max,
    input  logic [31:0] a,
    input  logic [31:0] c,
    output logic [31:0] y
);
    wire a_nan  = (a[30:23] == 8'hFF) && (a[22:0] != 0);
    wire c_nan  = (c[30:23] == 8'hFF) && (c[22:0] != 0);
    wire a_zero = (a[30:0] == 0);
    wire c_zero = (c[30:0] == 0);
    // a < c for non-NaN floats (+0 == -0)
    logic a_lt_c, c_lt_a;
    always_comb begin
        if (a_zero && c_zero)        begin a_lt_c = 1'b0; c_lt_a = 1'b0; end
        else if (a[31] != c[31])     begin a_lt_c = a[31]; c_lt_a = c[31]; end
        else if (!a[31])             begin a_lt_c = a[30:0] < c[30:0]; c_lt_a = c[30:0] < a[30:0]; end
        else                         begin a_lt_c = a[30:0] > c[30:0]; c_lt_a = c[30:0] > a[30:0]; end
    end
    always_comb begin
        if (a_nan || c_nan)          y = 32'h7FC0_0000;
        else if (a_zero && c_zero)   y = !a[31] ? a : (!c[31] ? c : a);
        else if (is_max)             y = a_lt_c ? c : a;
        else                         y = c_lt_a ? c : a;
    end
endmodule
