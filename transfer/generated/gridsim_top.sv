// gridsim_top.sv -- LOCAL multi-NSM grid harness top (pace/gridsim). NOT the atom13 gpu_grid.sv.
// NSM copies of nsm_full (any of the cores: core_grid_async / bonus / adapt / e5cnn) with per-core
// control and bus signals packed into wide vectors for the C++20 driver gridsim_main.cpp, which owns
// the global memory (latency + shared-bandwidth model), the grid sequencing and the logs.
// Every vector has 64 spare high bits so Verilator always maps it to VlWide (one access path in C++).
// Per-core status word (32 bits): [0] busy [1] done [2] gmem_req [3] gmem_we [4] gmem_local [5] gmem_atom
// [11:8] gmem_be [23:16] err. Per-core control word: [0] start [1] enqueue [2] gmem_ack.
module gridsim_top #(
    parameter int NSM = 4,
    parameter int ASYNC_GLD = 1,
    parameter int BONUS_B = 0, BONUS_MODE = 0, BONUS_LW = 9,
    parameter logic [31:0] LOADER_PC_LO = 32'hFFFFFFFF, LOADER_PC_HI = 32'hFFFFFFFF,
    parameter logic [31:0] PREFIX_BAR_PC = 32'hFFFFFFFF, PHASE_BAR_PC = 32'hFFFFFFFF,
    parameter int ADAPT = 0,
    parameter int AD_HYST = 3, AD_TPAIRS = 2, AD_MARGIN = 64, AD_DEADBAND = 256, AD_HORIZON = 64,
    parameter int AD_BACKOFF0 = 4, AD_BACKOFF_MAX = 256, AD_GRIDS = 0
) (
    input  logic                  clk, rst_n, param_we,
    input logic [1:0] x_arm,
    input logic x_dual,
    input logic [23:0] x_direct,
    input logic [1:0] x_ack,
    input logic [31:0] x_rdata,
    output logic [1:0] x_req,x_slots,
    output logic [31:0] x_addr0,x_addr1,
    output logic [2:0] x_id,
    output logic x_issue,x_need,x_paid,x_answer,x_hold,x_reserved,x_wb,
    input logic f_valid,
    input logic [31:0] f_pixel,
    output logic [5:0] f_activity,
    output logic [7:0] f_queries,f_word,
    output logic f_done,
    input logic [7:0] param_waddr, param_wdata,
    input  logic                  imem_we,
    input  logic [10:0]           imem_waddr,
    input  logic [63:0]           imem_wdata,
    input  logic [31:0]           stride, code_words, nctaid_x, smem_bytes,
    input  logic [15:0]           ntid_x,
    input  logic [NSM*32+63:0]    ctl,
    input  logic [NSM*32+63:0]    ctaid_x,
    input  logic [NSM*32+63:0]    gmem_rdata,
    output logic [NSM*32+63:0]    stat,
    output logic [NSM*32+63:0]    err_pc, gmem_wdata, inst_count, cycle_count,
    output logic [NSM*64+63:0]    gmem_addr
);
    wire [7:0] launch_hint = (ctl[0] && x_arm!=3) ? f_word : 8'hff;
    strip_encoder enc(.clk,.rst_n,.static_mode(x_arm==2),.valid(f_valid),.pixel(f_pixel),
            .query_count(f_queries),.activity(f_activity),.launch_word(f_word),.finished(f_done));
    initial if (NSM < 1 || NSM > 16) $fatal(1, "gridsim_top: NSM must be 1..16 (sm_id is 4 bits)");
    assign stat[NSM*32+63:NSM*32] = '0;
    assign err_pc[NSM*32+63:NSM*32] = '0;
    assign gmem_wdata[NSM*32+63:NSM*32] = '0;
    assign inst_count[NSM*32+63:NSM*32] = '0;
    assign cycle_count[NSM*32+63:NSM*32] = '0;
    assign gmem_addr[NSM*64+63:NSM*64] = '0;
    for (genvar n = 0; n < NSM; n++) begin : C
        logic busy, done, req, we, lo, at;
        logic [3:0] be, acmd;
        logic [7:0] err;
        logic [31:0] acomp;
        nsm_full #(.ASYNC_GLD(ASYNC_GLD), .BONUS_B(BONUS_B), .BONUS_MODE(BONUS_MODE), .BONUS_LW(BONUS_LW),
                   .LOADER_PC_LO(LOADER_PC_LO), .LOADER_PC_HI(LOADER_PC_HI), .PREFIX_BAR_PC(PREFIX_BAR_PC),
                   .PHASE_BAR_PC(PHASE_BAR_PC), .BONUS_STATS(0), .ADAPT(ADAPT),
                   .AD_HYST(AD_HYST), .AD_TPAIRS(AD_TPAIRS), .AD_MARGIN(AD_MARGIN), .AD_DEADBAND(AD_DEADBAND),
                   .AD_HORIZON(AD_HORIZON), .AD_BACKOFF0(AD_BACKOFF0), .AD_BACKOFF_MAX(AD_BACKOFF_MAX),
                   .AD_GRIDS(AD_GRIDS)
`ifdef GRIDSIM_RF_ROWS
                   , .RF_BANK_ROWS(`GRIDSIM_RF_ROWS)       // pace/e6/core_grid_e6rf.sv only
`endif
                   ) core (
            .clk, .rst_n, .imem_we, .imem_waddr, .imem_wdata,
            .param_we, .param_waddr, .param_wdata,
            .enqueue(ctl[n*32+1]), .sid(4'd0), .wb(7'd0), .rb(17'd0), .mb(17'd0), .stride, .occupied(16'd1),
             .x_arm,.x_dual,.x_direct,.x_ack,.x_rdata,.x_req,.x_slots,.x_addr0,.x_addr1,.x_id,.x_issue,.x_need,.x_paid,.x_answer,.x_hold,.x_reserved,.x_wb,
            .start(ctl[n*32]), .launch_hint(launch_hint), .code_words, .entry_pc(32'd0), .ntid_x, .ntid_y(16'd1), .ntid_z(16'd1),
            .sm_id(4'(n)), .ctaid_x(ctaid_x[n*32 +: 32]), .ctaid_y(32'd0), .ctaid_z(32'd0),
            .nctaid_x, .nctaid_y(32'd1), .nctaid_z(32'd1), .smem_bytes,
            .busy, .done, .err, .err_pc(err_pc[n*32 +: 32]),
            .gmem_local(lo), .gmem_atom(at), .acmd, .acomp,
            .gmem_req(req), .gmem_we(we), .gmem_addr(gmem_addr[n*64 +: 64]), .gmem_wdata(gmem_wdata[n*32 +: 32]),
            .gmem_be(be), .gmem_ack(ctl[n*32+2]), .gmem_rdata(gmem_rdata[n*32 +: 32]),
            .inst_count(inst_count[n*32 +: 32]), .cycle_count(cycle_count[n*32 +: 32]));
        assign stat[n*32 +: 32] = {8'd0, err, 4'd0, be, 2'd0, at, lo, we, req, done, busy};
    end
endmodule
