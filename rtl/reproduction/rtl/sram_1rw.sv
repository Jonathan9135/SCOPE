// sram_1rw.sv -- single-port synchronous SRAM, registered read data, byte write mask.
// Behavioural model; in the physical flow each instance is replaced by (an array
// of) sky130 SRAM macros with the same port behaviour.
module sram_1rw #(
    parameter int WORDS = 1024,
    parameter int BITS  = 32,
    parameter int AW    = $clog2(WORDS)
) (
    input  logic                clk,
    input  logic                en,
    input  logic                we,
    input  logic [AW-1:0]       addr,
    input  logic [BITS-1:0]     wdata,
    input  logic [BITS/8-1:0]   wmask,
    output logic [BITS-1:0]     rdata
);
    logic [BITS-1:0] mem [0:WORDS-1];
    always_ff @(posedge clk) begin
        if (en) begin
            if (we) begin
                for (int b = 0; b < BITS/8; b++)
                    if (wmask[b]) mem[addr][b*8 +: 8] <= wdata[b*8 +: 8];
            end else begin
                rdata <= mem[addr];
            end
        end
    end
endmodule
