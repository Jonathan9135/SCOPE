// core_grid_async.sv -- atom13 grid core (module nsm_full, same ports as core_grid.sv)
// with the nonblocking global loads of nsm_full.sv (ASYNC_GLD).
// SIMT NSM core executing unchanged NTAS1 code (ntsim v1.4.0 semantics).
//
// Organisation
// 32 physical execution lanes per warp.
// One full warp per execution group.
//   * One warp instruction in the main pipeline; round-robin warp scheduler
//     over ready warps (live, not at a barrier, not asleep); BAR.SYNC per CTA.
//   * ASYNC_GLD=0: exactly the blocking core_grid.sv (all additions are gated
//     by a constant and fold away).
//   * ASYNC_GLD=1: global loads (LD / 0x62 any width, LD128; explicit global
//     space, or generic space when every active lane resolves to global and
//     passes the blocking LSU's range checks) are nonblocking. At EXEC the
//     per-lane addresses, mask, width and destination are captured by a
//     single-entry async load unit and the instruction retires from the main
//     pipeline. The unit runs the global accesses (same word/byte splitting
//     as the blocking LSU, request and all sidebands held until gmem_ack) and
//     writes the results back through the single RF write port in cycles the
//     main pipeline leaves it free (not S_CLR / S_RD / S_WB).
//     A per-warp scoreboard (pending destination range) blocks RAW/WAW users;
//     a blocked instruction is replayed: the warp sleeps (not schedulable) and
//     the main pipeline serves other warps. Every instruction that may use the
//     global bus (global/local/generic LD/ST of any kind, global atomics) and
//     is not captured waits for the unit to be idle (drain => global accesses
//     stay in program order, every ST/ATOM sees earlier LDs completed); unit
//     access is granted round-robin among waiting warps through a reservation.
//     Difference to nsm_full: a waiter keeps its ticket (w_uwait) until it
//     claims the unit, also while awake after a wake, so it cannot be skipped
//     (nsm_full clears all tickets on every wake; with 8+ contending warps a
//     waiter could see more than N-1 grants to others).
//     Shared-memory atomics compute with inst[11:8], not the acmd port (the
//     port carries the async load's command while the unit owns the bus).
//     MEMBAR waits for the warp's own pending load (any destination, incl. RZ).
//     A CTA's BAR.SYNC release waits while the unit holds a load of one of
//     that CTA's warps; CTA-set end (S_FIN/done) waits for the unit to drain;
//     an error aborts it after the in-flight bus access is acked.
//   * Register file: 32 single-port banks (one per lane), address
//     {warp, reg}; RZ (255) reads 0, writes dropped.
//   * Predicates P0..P6 per thread in flops; PT = 7 constant true.
//   * Shared memory: single-port SRAM, byte addressed, bounds-checked against
//     the launch's dynamic size. Global memory: external word bus with byte
//     enables (unaligned accesses split into byte accesses). Constant bank 0:
//     PARAM_BYTES of parameters, zero above, 69632-byte limit as in ntsim.
//   * RF and shared memory are cleared at each CTA start (ntsim zeroes both).
//   * Anything outside the supported set stops the core with an error code.
//
// Error codes (err): 1 unsupported opcode/encoding, 2 divergent branch with no
// reconvergence point (ntsim ERR_NO_IPDOM), 3 partial/predicated barrier,
// 4 shared out of range, 5 const out of range, 6 unsupported address space,
// 7 partial EXIT, 8 misaligned branch target, 9 bad memory width,
// 10 PC outside code, 11 barrier id mismatch, 12 unsupported special register,
// 13 launch configuration too large.
module nsm_full #(
    parameter int NUM_WARPS   = 64,
    parameter int RF_REGS     = 256,
    parameter int IMEM_WORDS  = 2048,
    parameter int SMEM_BYTES  = 49152,
    parameter int PARAM_BYTES = 256,
    parameter int NAN_STYLE   = 0,     // FP NaN bits: 0 x86 (H20 ntsim), 1 AArch64
    parameter int ASYNC_GLD   = 1      // 1: nonblocking global loads, 0: exact blocking core_grid
) (
    input  logic        clk,
    input  logic        rst_n,
    // instruction memory load (core idle)
    input  logic        imem_we,
    input  logic [$clog2(IMEM_WORDS)-1:0] imem_waddr,
    input  logic [63:0] imem_wdata,
    // parameter load (core idle)
    input  logic        param_we,
    input  logic [$clog2(PARAM_BYTES)-1:0] param_waddr,
    input  logic [7:0]  param_wdata,
    // CTA launch
input logic enqueue,input logic [3:0] sid,input logic [6:0] wb,input logic [16:0] rb,mb,input logic [31:0] stride,input logic [15:0] occupied,
    input  logic        start,
    input  logic [31:0] code_words,
    input  logic [31:0] entry_pc,
    input  logic [15:0] ntid_x, ntid_y, ntid_z,
    input logic [3:0] sm_id, input  logic [31:0] ctaid_x, ctaid_y, ctaid_z,
    input  logic [31:0] nctaid_x, nctaid_y, nctaid_z,
    input  logic [31:0] smem_bytes,
    output logic        busy,
    output logic        done,          // one-cycle pulse at CTA end (also on error)
    output logic [7:0]  err,
    output logic [31:0] err_pc,
    // global memory bus
output logic gmem_local,gmem_atom,output logic [3:0] acmd,output logic [31:0] acomp,
    output logic        gmem_req,
    output logic        gmem_we,
    output logic [63:0] gmem_addr,     // word aligned
    output logic [31:0] gmem_wdata,
    output logic [3:0]  gmem_be,
    input  logic        gmem_ack,
    input  logic [31:0] gmem_rdata,
    // statistics
    output logic [31:0] inst_count,
    output logic [31:0] cycle_count
);
/*verilator hier_block*/
    localparam int WW   = (NUM_WARPS > 1) ? $clog2(NUM_WARPS) : 1;
localparam int RFW=2048;
localparam int RFAW=14;
    localparam int IAW  = $clog2(IMEM_WORDS);
    localparam int SWORDS = SMEM_BYTES / 4;
    localparam int SAW  = $clog2(SWORDS);
    localparam int PAW  = $clog2(PARAM_BYTES);
    localparam logic [7:0] RZ = 8'd255;
    localparam bit ASYNC = (ASYNC_GLD != 0);

    // opcodes
    localparam logic [6:0] OP_NOP=7'h00, OP_MOV=7'h01, OP_MOV32I=7'h02, OP_S2R=7'h03, OP_LDC=7'h04,
        OP_IADD=7'h10, OP_IMUL=7'h13, OP_ISUB=7'h14, OP_LOP=7'h16, OP_SHL=7'h18, OP_SHR=7'h19,
        OP_FADD=7'h30, OP_FSUB=7'h31, OP_FMUL=7'h32, OP_FFMA=7'h33, OP_FMNMX=7'h34,
        OP_SETP=7'h40, OP_BRA=7'h50, OP_BAR=7'h55, OP_MEMBAR=7'h56, OP_EXIT=7'h57, OP_YIELD=7'h58,
        OP_LD=7'h60, OP_ST=7'h61, OP_LD128=7'h66, OP_ST128=7'h67;

    // states
    typedef enum logic [4:0] {S_IDLE, S_CLR, S_SCHED, S_FETCH, S_FETCH2, S_ISSUE, S_CONST,
                              S_QSTART, S_RD, S_EXEC, S_LSU, S_WB, S_NEXTQ, S_FIN,S_MERGE,S_PATH,S_DIV} state_t;
    state_t st;
logic [4:0] div_cycle;
logic [31:0][31:0] quotient,remainder,denom;


    // ------------------------------------------------------------ launch config
    logic [15:0] c_ntx, c_nty, c_ntz;
logic [31:0] c_ncx,c_ncy,c_ncz,c_smem,c_code;
logic [15:0][31:0] xx,yy,zz;
logic [15:0][13:0] smbase;
logic [63:0][3:0] owner;
logic [63:0][5:0] local_w;
logic [63:0][10:0] rfbase;
wire [31:0] nw=(32'(ntid_x)*32'(ntid_y)*32'(ntid_z)+31)>>5;
always_ff @(posedge clk) if(enqueue) begin
 xx[sid]<=ctaid_x;yy[sid]<=ctaid_y;zz[sid]<=ctaid_z;smbase[sid]<=mb[15:2];
 for(int i=0;i<64;i++) if(i>=int'(wb) && i<int'(wb)+nw)begin
  owner[i]<=sid;local_w[i]<=6'(i-int'(wb));
  rfbase[i]<=rb[15:5]+11'((i-int'(wb))*stride);
 end
end
    logic [10:0] c_nthreads;

    // ------------------------------------------------------------ warp state
    logic [NUM_WARPS-1:0][31:0]       w_pc;
    logic [NUM_WARPS-1:0][31:0]       w_valid;
logic [63:0][31:0] surviving;
logic [63:0][4:0] depth;
logic [31:0] rpc[0:2047],resume_pc[0:2047],saved[0:2047];
logic parent[0:2047];
logic [1023:0] lr[0:63];
logic [31:0] remaining;
logic [31:0][31:0] destinations;
logic first_path;
    logic [NUM_WARPS-1:0]             w_live;
    logic [NUM_WARPS-1:0]             w_bar;
    logic [NUM_WARPS-1:0][3:0]        w_barid;
    logic [NUM_WARPS-1:0][31:0][6:0]  w_pred;
    logic [WW-1:0]                    rr;
    // async-load bookkeeping (constant 0 when ASYNC_GLD = 0)
    logic [NUM_WARPS-1:0]             w_sleep;  // replayed, waits for a wake event
    logic [NUM_WARPS-1:0]             w_uwait;  // ... and wants the load unit
    logic [NUM_WARPS-1:0]             w_sbv;    // scoreboard: pending load dest range
    logic [NUM_WARPS-1:0][7:0]        w_sbr;    //   first register
    logic [NUM_WARPS-1:0][2:0]        w_sbn;    //   register count (1..4)
    logic                             resv_v;   // unit reserved for warp resv
    logic [WW-1:0]                    resv;
    logic [WW-1:0]                    ulast;    // last warp granted the unit

    // ------------------------------------------------------------ parameters
    logic [PARAM_BYTES-1:0][7:0] prm;
    logic [63:0] cb_addr;            // shared constant-bank byte read port
    logic [7:0]  cb_data;
    always_comb begin
        cb_data = 8'd0;
        for (int i = 0; i < PARAM_BYTES; i++)
            if (cb_addr == 64'(i)) cb_data = prm[i];
    end
    logic [63:0] cval;               // LDC value assembled over up to 8 cycles
    logic [2:0]  cidx;

    // ------------------------------------------------------------ current instruction
    logic [WW-1:0] cw;
wire [4:0] sp=depth[cw];
wire [10:0] tos={cw,sp};
wire [10:0] below=tos-11'd1;
wire [10:0] above=tos+11'd1;
    logic [31:0]   cpc;
    logic [63:0]   inst;
    logic [31:0]   emask;
    logic [1:0]    q;
    wire  [6:0]  op  = inst[63:57];
    wire         ig  = inst[56], ign = inst[55];
    wire  [2:0]  igp = inst[54:52];
    wire  [3:0]  im  = inst[51:48];
    wire  [7:0]  fd  = inst[47:40], fa = inst[39:32];
    wire         is_memop = (op == OP_LD) || (op==7'h62) || (op == OP_ST) || (op == OP_LD128) || (op == OP_ST128);
    wire         is_mfmt  = is_memop && inst[23];        // M (register offset) vs MI
    wire         is_mi    = (op == OP_LDC) || (is_memop && !inst[23]);
    wire  [7:0]  fc  = is_mi ? 8'd0 : inst[31:24];
    wire  [7:0]  fx  = is_mi ? inst[31:24] : inst[23:16];
    wire  [15:0] simm16 = inst[15:0];
    wire  [31:0] imm32  = inst[39:8];
    wire  [7:0]  ix     = inst[7:0];                      // I-format x
    wire  [25:0] imm26  = inst[47:22];
    wire  [5:0]  bx     = inst[21:16];                    // B-format x
    wire  [7:0]  xop    = (op == OP_MOV32I) ? ix : fx;

    // memory op properties
    wire         ld_st_store = (op == OP_ST) || (op == OP_ST128);
    wire  [3:0]  mwidth = (op == OP_LD128 || op == OP_ST128) ? 4'd10 : fx[6:3];
localparam logic [6:0] OP_CVTA=7'h05;
localparam logic [63:0] SH=64'h10000000000, LOC=64'h20000000000, CON=64'h30000000000;
wire atomic_op=(op==7'h63 || op==7'h64);
wire [2:0] space_code=fx[2:0];
function automatic logic [63:0] lbase(input logic [4:0] lane);
 lbase=LOC+{34'b0,cw,lane,19'b0};
endfunction
wire [63:0] shbase=SH+{48'b0,smbase[owner[cw]],2'b0};
    logic [4:0]  mbytes;
    always_comb begin
        case (mwidth)
            4'd0, 4'd1:       mbytes = 5'd1;
            4'd2, 4'd3, 4'd9: mbytes = 5'd2;
            4'd4, 4'd5, 4'd7: mbytes = 5'd4;
            4'd6, 4'd8:       mbytes = 5'd8;
            4'd10:            mbytes = 5'd16;
            default:          mbytes = 5'd0;
        endcase
    end
    wire [2:0] mwords = (mbytes > 5'd4) ? mbytes[4:2] : 3'd1;   // 32-bit chunks
    wire       wide = (space_code==4 || mbytes > 5'd4);

    // ------------------------------------------------------------ operand slots
    // slot 0 A, 1 A+1, 2 C, 3 C+1, 4..7 D..D+3 ; [slot][lane]
    logic [7:0][31:0][31:0] slot;
    logic [7:0]            need;
    logic [7:0]            rem;
logic [3:0] pend_v,grant;
logic [3:0][2:0] pend_s,chosen;
logic [7:0] consumed;
    function automatic logic [7:0] slot_reg(input logic [2:0] s, input logic [7:0] a, c, d);
        case (s)
            3'd0: slot_reg = a;      3'd1: slot_reg = a + 8'd1;
            3'd2: slot_reg = c;      3'd3: slot_reg = c + 8'd1;
            default: if(s==4 && atomic_op)slot_reg=inst[7:0];else slot_reg = d + {5'd0, s - 3'd4};
        endcase
    endfunction
    always_comb begin
        need = 8'h00;
        case (op)
 7'h51:need=1;
            OP_MOV:                          need = 8'b0000_0001;
 7'h07: need=0;
 7'h1d,7'h1e,7'h1f: need=1;
 7'h12: need=(fx[5:3]==2)?8'h35:8'h15;
 7'h1b,7'h1c: need=8'h15;
 7'h06,7'h08,7'h09,7'h11,7'h15,7'h17,7'h1a: need=8'h05;
 7'h20,7'h24,7'h25,7'h3c,7'h3d,7'h41:need=1;
 7'h21,7'h22,7'h23:need=5;
 7'h35,7'h3e:need=8'h15;
 7'h42,7'h43:need=0;
 7'h63,7'h64:need=inst[11:8]==8 ? 8'h15 : 8'h05;
 OP_CVTA: need=(fc==RZ)?8'h03:8'h0f;
            OP_IADD, OP_ISUB:                need = (fx[2:0] == 3'd6) ? 8'b0000_1111 : 8'b0000_0101;
            OP_IMUL, OP_SHL, OP_SHR, OP_SETP,
            OP_FADD, OP_FSUB, OP_FMUL, OP_FMNMX: need = 8'b0000_0101;
            OP_LOP:                          need = fx[2] ? 8'b0000_0001 : 8'b0000_0101;
            OP_FFMA:                         need = 8'b0001_0101;
            7'h62, OP_LD, OP_LD128, OP_ST, OP_ST128: begin
                need[0] = 1'b1;
                need[1] = wide && (fa != RZ);
                need[2] = is_mfmt;
                need[3] = is_mfmt && wide && (fc != RZ);
                if (ld_st_store) begin
                    need[4] = 1'b1;
                    need[5] = (mwords > 3'd1);
                    need[6] = (mwords > 3'd2);
                    need[7] = (mwords > 3'd3);
                end
            end
            default: ;
        endcase
    end

    // ------------------------------------------------------------ results
    logic [31:0][3:0][31:0] res;
    logic [2:0]            nwr;       // number of result words
    logic [2:0]            wj;        // writeback word index
    logic [31:0]            qmask;     // active lanes this quarter
    assign qmask = emask;

    // ------------------------------------------------------------ lane datapaths
    logic [31:0][31:0] lr0, lr1;
    logic [31:0]       lcmp;
    for (genvar l = 0; l < 32; l++) begin : g_lane
        lane_exec #(.NAN_STYLE(NAN_STYLE)) u_ex (.op(op), .m(im), .x((op==7'h35 || op==7'h3e)?{4'h2,fx[3:0]}:(op==7'h41)?ix:xop), .cfield(inst[31:24]), .imm32(imm32),
                        .va(slot[0][l]), .va1(slot[1][l]), .vc((op==7'h41)?imm32:slot[2][l]), .vc1(slot[3][l]),
                        .vd(slot[4][l]), .r0(lr0[l]), .r1(lr1[l]), .cmp(lcmp[l]));
    end

    // ------------------------------------------------------------ RF banks
    logic             rf_en, rf_we;
    logic [RFAW-1:0]  rf_addr;
    logic [31:0]       rf_lane_we;
logic [31:0][31:0] rf_wdata;
logic [3:0][31:0][31:0] bank_data;
logic [3:0][8:0] rdrow;
// Within a group of four warps each bank holds exactly stride rows.
function automatic logic [10:0] bank_address(input logic [5:0] w,input logic [7:0] r);
 logic [1:0] b;
 logic [10:0] row;
 b=w[1:0]+r[1:0];
 row=11'(w[5:2])*11'(stride)+11'(w[1:0])*11'(stride[7:2])+11'(r[7:2]);
 for(int j=0;j<3;j++) if(j<int'(w[1:0]) && (b-2'(j))<stride[1:0]) row=row+1'b1;
 bank_address={row[8:0],b};
endfunction
always_comb begin
 grant=0;chosen=0;consumed=0;rdrow=0;
 for(int k=0;k<8;k++)begin
  logic [7:0] r;
  logic [10:0] addr;
  r=slot_reg(3'(k),fa,fc,fd);addr=bank_address(cw,r);
  if(st==S_RD && rem[k])begin
   if(r==RZ)consumed[k]=1;
   else if(!grant[addr[1:0]])begin
    grant[addr[1:0]]=1;chosen[addr[1:0]]=3'(k);consumed[k]=1;
    rdrow[addr[1:0]]=addr[10:2];
   end
  end
 end
end
for(genvar b=0;b<4;b++)begin:g_bank
 wire wr=rf_en && rf_we && rf_addr[1:0]==2'(b);
 wire [8:0] row=wr?rf_addr[10:2]:rdrow[b];
 for(genvar l=0;l<32;l++)begin:g_lane_rf
  sram_1rw #(.WORDS(512),.BITS(32)) u_rf(.clk(clk),.en(grant[b] || (wr && rf_lane_we[l])),.we(wr),.addr(row),.wdata(rf_wdata[l]),.wmask(4'hf),.rdata(bank_data[b][l]));
 end
end

    // ------------------------------------------------------------ IMEM / SMEM
    logic            im_en, im_we;
    logic [IAW-1:0]  im_addr;
    logic [63:0]     im_rdata;
    sram_1rw #(.WORDS(IMEM_WORDS), .BITS(64)) u_imem (
        .clk(clk), .en(im_en), .we(im_we), .addr(im_addr), .wdata(imem_wdata),
        .wmask(8'hFF), .rdata(im_rdata));
    logic            sm_en, sm_we;
    logic [SAW-1:0]  sm_addr;
    logic [31:0]     sm_wdata, sm_rdata;
    logic [3:0]      sm_be;
    sram_1rw #(.WORDS(SWORDS), .BITS(32)) u_smem (
        .clk(clk), .en(sm_en), .we(sm_we), .addr(sm_addr), .wdata(sm_wdata),
        .wmask(sm_be), .rdata(sm_rdata));

    // ------------------------------------------------------------ clear sweep
    logic [RFAW:0] clr_i;
    logic [RFAW:0] clr_rf_n;
    logic [SAW:0]  clr_sm_n;

    // ------------------------------------------------------------ LSU state
    typedef enum logic [2:0] {L_LANE, L_CHUNK, L_ACC, L_WAIT, L_DONE} lsu_t;
    lsu_t          ls;
    logic [4:0]    ll;            // lane
    logic [2:0]    lj;            // chunk
    logic [1:0]    lk;            // byte within chunk
    logic [63:0]   laddr;         // thread base address
    logic [31:0]   lword;         // load accumulator
    logic [7:0][31:0] lsel;          // slots of lane ll
    always_comb begin
        lsel = '0;
        for (int l = 0; l < 32; l++) if (ll == 5'(l)) for (int k = 0; k < 8; k++) lsel[k] = slot[k][l];
    end
    // gmem_atom / acmd / acomp / gmem_local: driven after the async unit (sideband mux)
 wire [63:0] effective = atomic_op ? {32'd0,lsel[0]} : {lsel[1], lsel[0]} +
                               (is_mfmt ? {lsel[3], lsel[2]} : {{48{simm16[15]}}, simm16});
wire flat_op=space_code==4;
wire [2:0] mspace=flat_op ? effective[42:40] : space_code;
wire [63:0] base_addr=(mspace==2)?lbase(ll):(mspace==1)?shbase:(mspace==3)?CON:0;
wire [63:0] lane_addr=flat_op ? effective-base_addr : effective;
wire [63:0] local_phys=64'h800000000+{30'b0,sm_id,30'b0}+(lbase(ll)-LOC)+lane_addr;
    wire  [2:0]    csize  = (mbytes >= 5'd4) ? 3'd4 : mbytes[2:0];
    wire  [63:0]   chunk_addr = laddr + {59'd0, lj, 2'b00};
    wire           word_acc = (csize == 3'd4) && (chunk_addr[1:0] == 2'b00) && (mspace != 3'd3);
    wire  [63:0]   acc_addr = word_acc ? chunk_addr : (chunk_addr + {62'd0, lk});
    wire  [31:0]   st_word  = (lj == 3'd0) ? lsel[4] : (lj == 3'd1) ? lsel[5] : (lj == 3'd2) ? lsel[6] : lsel[7];
    wire  [3:0]    acc_be   = word_acc ? 4'hF : (4'b0001 << acc_addr[1:0]);
    wire  [31:0]   acc_wdata = word_acc ? st_word : ({4{st_word[8*lk +: 8]}});

    function automatic logic [31:0] extend(input logic [31:0] v, input logic [3:0] w);
        case (w)
            4'd0:       extend = {24'd0, v[7:0]};
            4'd1:       extend = {{24{v[7]}}, v[7:0]};
            4'd2, 4'd9: extend = {16'd0, v[15:0]};
            4'd3:       extend = {{16{v[15]}}, v[15:0]};
            default:    extend = v;
        endcase
    endfunction

    // ------------------------------------------------------------ guard
    logic [31:0][6:0] cpred;         // predicates of the current warp
    always_comb begin
        cpred = '0;
        for (int w = 0; w < NUM_WARPS; w++) if (cw == WW'(w)) cpred = w_pred[w];
    end
    logic [31:0][6:0] qpred;          // ... of the current warp
    always_comb begin
        qpred = '0;
        for (int qq = 0; qq < 1; qq++) if (q == 2'(qq)) for (int l = 0; l < 32; l++) qpred[l] = cpred[l];
    end
    logic [31:0] setp_val;            // SETP result per lane after combine
    always_comb begin
        for (int l = 0; l < 32; l++) begin
            logic old;
            old = (fc[2:0] == 3'd7) ? 1'b1 : qpred[l][fc[2:0]];
            case (inst[9:8])          // y[1:0] = combine
                2'd0: setp_val[l] = lcmp[l] & old;
                2'd1: setp_val[l] = lcmp[l] | old;
                2'd2: setp_val[l] = lcmp[l] ^ old;
                default: setp_val[l] = lcmp[l];
            endcase
        end
    end
    logic [31:0] guardv;
    always_comb begin
        for (int t = 0; t < 32; t++) begin
            logic pv;
            pv = (igp == 3'd7) ? 1'b1 : cpred[t][igp];
            guardv[t] = !ig ? 1'b1 : (ign ? !pv : pv);
        end
    end

    // ------------------------------------------------------------ scheduler pick
    logic [NUM_WARPS-1:0] ready;
    logic                 pick_v;
    logic [WW-1:0]        pick;
    logic                 all_bar;
    always_comb begin
        ready = w_live & ~w_bar & ~(w_sleep & {NUM_WARPS{ASYNC}});
        all_bar = (w_live != 0) && ((w_live & ~w_bar) == 0);
        pick_v = 1'b0; pick = '0;
        for (int i = NUM_WARPS; i >= 1; i--) begin
            int idx;
            idx = (int'(rr) + i) % NUM_WARPS;
            if (ready[idx]) begin pick_v = 1'b1; pick = idx[WW-1:0]; end
        end
    end
    logic bar_ids_same;
logic [63:0] unblock;
always_comb begin
 logic [15:0] blocked,seen,mismatch;
 logic [15:0][3:0] bid;
 blocked=0;seen=0;mismatch=0;bid=0;unblock=0;
 for(int i=0;i<64;i++) if(w_live[i]) begin
  if(!w_bar[i]) blocked[owner[i]]=1;
  else begin
   if(seen[owner[i]] && bid[owner[i]]!=w_barid[i]) mismatch[owner[i]]=1;
   seen[owner[i]]=1;bid[owner[i]]=w_barid[i];
  end
 end
 for(int i=0;i<64;i++) unblock[i]=w_live[i] && !blocked[owner[i]];
 bar_ids_same=!(|(mismatch & ~blocked));
end

    // ------------------------------------------------------------ S2R values
    logic [31:0][31:0] sr0;
logic [31:0][31:0] srhi;
    logic             sr_ok;
    logic             sr_wide;
    always_comb begin
        logic oned;
        oned = (c_nty == 16'd1) && (c_ntz == 16'd1);
 srhi='0;
        sr_ok = 1'b1; sr_wide = 1'b0;
        for (int l = 0; l < 32; l++) begin
            logic [31:0] tid;
            tid = 32'({local_w[cw], 5'd0}) + {27'd0, 5'(l)};
            case (fx[5:0])
                6'd0: sr0[l] = oned ? tid : tid % 32'(c_ntx);
                6'd1: sr0[l] = oned ? 0 : (tid / 32'(c_ntx)) % 32'(c_nty);
                6'd2: sr0[l] = oned ? 0 : (tid / 32'(c_ntx)) / 32'(c_nty);
                6'd8:  sr0[l] = xx[owner[cw]];
                6'd9:  sr0[l] = yy[owner[cw]];
                6'd10: sr0[l] = zz[owner[cw]];
                6'd11: sr0[l] = {16'd0, c_ntx};
                6'd12: sr0[l] = {16'd0, c_nty};
                6'd13: sr0[l] = {16'd0, c_ntz};
                6'd14: sr0[l] = c_ncx;
                6'd19: sr0[l] = c_ncy;
                6'd20: sr0[l] = c_ncz;
                6'd16: sr0[l] = {28'd0,sm_id}; 6'd24:sr0[l]=lr[cw][l*32+:32];6'd41: sr0[l] = 32'd0;
                6'd17: sr0[l] = cycle_count;
                6'd18: sr0[l] = 32'd0;
                6'd21: sr0[l] = {27'd0, 5'(l)};
                6'd22, 6'd40: sr0[l] = {{(32-WW){1'b0}}, local_w[cw]};
                6'd32: begin sr0[l] = 32'd0; sr_wide = 1'b1; end
 6'd33: begin {srhi[l],sr0[l]}=shbase;sr_wide=1;end
 6'd34: begin {srhi[l],sr0[l]}=lbase(5'(l));sr_wide=1;end
                default: begin sr0[l] = 32'd0; sr_ok = 1'b0; end
            endcase
        end
    end

    // LDC address / value
    wire [3:0]  ldc_bank = fx[3:0];
    wire        ldc_w64  = (fx[6:5] == 2'd1);
    wire [63:0] ldc_addr = (ldc_bank == 4'd0) ? {48'd0, simm16} : ({60'd0, ldc_bank} * 64'd65536 + {48'd0, simm16});
    wire        ldc_oob = (ldc_addr + (ldc_w64 ? 64'd8 : 64'd4)) > 64'd69632;

    // branch target (relative to this instruction's PC)
    wire [31:0] bra_tgt = bx[0] ? {{6{imm26[25]}}, imm26} * 32'd8 : cpc + {{6{imm26[25]}}, imm26} * 32'd8;

    // ------------------------------------------------------------ async global load unit
    // Everything below is gated by ASYNC (a constant): with ASYNC_GLD = 0 the
    // unit never leaves A_IDLE, no warp sleeps or replays, and every mux below
    // selects the original core_grid path.
    typedef enum logic [1:0] {A_IDLE, A_NEXT, A_ACC, A_WB} async_t;
    async_t                 as;
    logic [WW-1:0]          a_w;          // owning warp
    logic [7:0]             a_fd;         // first destination register
    logic [3:0]             a_mw;         // width code (sign/zero extension)
    logic [2:0]             a_nw;         // 32-bit words per thread
    logic [2:0]             a_cs;         // chunk size in bytes
    logic [3:0]             a_acmd;       // inst[11:8] of the load: acmd as the blocking LSU drives it
    logic [31:0]            a_mask;       // lanes to write back
    logic [31:0]            a_rem;        // lanes not yet started
    logic [31:0][63:0]      a_addr;       // per-lane byte address
    logic [31:0][3:0][31:0] a_res;        // per-lane load data
    logic [4:0]             a_l;          // current lane
    logic [2:0]             a_j;          // current chunk
    logic [1:0]             a_k;          // current byte (split access)
    logic [31:0]            a_word;       // byte accumulator
    logic [2:0]             a_wj;         // writeback word
    wire a_busy  = ASYNC && (as != A_IDLE);
    wire a_bus   = ASYNC && (as == A_ACC);   // unit drives the global bus
    // the warp being issued owns the load the unit holds (single entry: the
    // unit holds at most one load; set from capture to retire, any fd incl. RZ)
    wire a_own   = a_busy && (a_w == cw);
    wire a_abort = (st == S_FIN);         // error: finish the bus access, drop the rest
    // RF write port is free when the main pipeline neither reads (S_RD: bank
    // row mux) nor writes (S_CLR, S_WB) the banks this cycle
    wire rf_free = (st != S_CLR) && (st != S_RD) && (st != S_WB);
    // loads the unit can take (static part of the decision)
    wire gld_op   = ASYNC && (op == OP_LD || op == 7'h62 || op == OP_LD128);
    // explicit global space: captured unless a lane fails the range check (=> error 6)
    wire gld_sure = gld_op && (space_code == 3'd0);

    // per-lane address for the whole warp (captured in one cycle) and the
    // dynamic part: every active lane is global and passes the checks the
    // blocking LSU makes in L_LANE (else the blocking LSU runs and reports)
    logic [31:0][63:0] lane_addr_v;
    logic              lanes_gok;
    always_comb begin
        lanes_gok = 1'b1;
        for (int l = 0; l < 32; l++) begin
            logic [63:0] e;
            e = {slot[1][l], slot[0][l]} +
                (is_mfmt ? {slot[3][l], slot[2][l]} : {{48{simm16[15]}}, simm16});
            lane_addr_v[l] = e;           // global: lane_addr = effective (base 0)
            if (qmask[l]) begin
                if (flat_op && e[63:40] != 24'd0) lanes_gok = 1'b0;    // generic: not global / bad
                if (e > 64'h180000000 - 64'(mbytes)) lanes_gok = 1'b0; // global range (fail 6)
            end
        end
    end
    // capture: main pipeline at EXEC of an eligible global load (qmask != 0 there)
    wire a_cap = (st == S_EXEC) && gld_op && (space_code == 3'd0 || flat_op) && lanes_gok;

    logic [63:0] a_base;
    always_comb begin
        a_base = '0;
        for (int l = 0; l < 32; l++) if (a_l == 5'(l)) a_base = a_addr[l];
    end
    wire  [63:0] a_chunk = a_base + {59'd0, a_j, 2'b00};
    wire         a_wacc  = (a_cs == 3'd4) && (a_chunk[1:0] == 2'b00);
    wire  [63:0] a_acc   = a_wacc ? a_chunk : (a_chunk + {62'd0, a_k});
    wire  [3:0]  a_be    = a_wacc ? 4'hF : (4'b0001 << a_acc[1:0]);
    logic [4:0]  a_nxt;                   // lowest lane still to do
    always_comb begin
        a_nxt = 5'd0;
        for (int l = 31; l >= 0; l--) if (a_rem[l]) a_nxt = 5'(l);
    end
    wire [7:0] a_wreg    = a_fd + {5'd0, a_wj};
    wire       a_wb_go   = ASYNC && (as == A_WB) && !a_abort && (a_fd != RZ) && rf_free;
    wire       a_wb_last = ({1'b0, a_wj} + 4'd1 >= {1'b0, a_nw});
    wire       a_retire  = ASYNC && (as == A_WB) && !a_abort && ((a_fd == RZ) || (rf_free && a_wb_last));

    // stable request sidebands: while the unit owns the bus the main pipeline
    // runs other instructions, so the sidebands must not follow inst / lsel
    assign gmem_local = a_bus ? 1'b0   : (mspace == 3'd2);
    assign gmem_atom  = a_bus ? 1'b0   : atomic_op;
    assign acmd       = a_bus ? a_acmd : inst[11:8];
    assign acomp      = a_bus ? 32'd0  : lsel[4];    // slot 4 is 0 for a load

    // ------------------------------------------------------------ scoreboard / issue gating
    logic       sb_v;
    logic [7:0] sb_r;
    logic [2:0] sb_n;
    always_comb begin
        sb_v = 1'b0; sb_r = 8'd0; sb_n = 3'd0;
        for (int w = 0; w < NUM_WARPS; w++)
            if (cw == WW'(w)) begin sb_v = w_sbv[w]; sb_r = w_sbr[w]; sb_n = w_sbn[w]; end
    end
    function automatic logic sb_pend(input logic [7:0] r, input logic v, input logic [7:0] b,
                                     input logic [2:0] n);
        logic [7:0] d;
        d = r - b;                        // wraps like the RF register index (fd + j)
        sb_pend = v && (r != RZ) && (d < {5'd0, n});
    endfunction
    logic [2:0] dst_n;                    // registers written by the instruction at issue
    always_comb begin
        case (op)
            OP_MOV32I:        dst_n = ix[0] ? 3'd2 : 3'd1;
            OP_IADD, OP_ISUB: dst_n = (fx[2:0] == 3'd6) ? 3'd2 : 3'd1;
            OP_IMUL:          dst_n = (fx[5:3] == 3'd2) ? 3'd2 : 3'd1;
            7'h12:            dst_n = (fx[5:3] == 3'd2) ? 3'd2 : 3'd1;
            OP_MOV, OP_LOP, OP_SHL, OP_SHR,
            OP_FADD, OP_FSUB, OP_FMUL, OP_FFMA, OP_FMNMX,
            7'h06, 7'h07, 7'h08, 7'h09, 7'h11, 7'h15, 7'h17, 7'h1a, 7'h1b, 7'h1c,
            7'h1d, 7'h1e, 7'h1f, 7'h20, 7'h21, 7'h22, 7'h23, 7'h24, 7'h25,
            7'h35, 7'h3c, 7'h3d, 7'h3e: dst_n = 3'd1;
            OP_CVTA:          dst_n = 3'd2;
            OP_S2R:           dst_n = sr_wide ? 3'd2 : 3'd1;
            OP_LDC:           dst_n = ldc_w64 ? 3'd2 : 3'd1;
            OP_LD, 7'h62, OP_LD128,
            7'h63, 7'h64:     dst_n = (fd == RZ) ? 3'd0 : mwords;   // ATOM returns the old value
            default:          dst_n = 3'd0; // ST*, predicates, branches, BAR, EXIT, NOPs
        endcase
    end
    logic sb_hit;                         // reads or writes a pending register
    always_comb begin
        sb_hit = 1'b0;
        for (int s = 0; s < 8; s++)       // slot_reg: slot 4 of an atomic is inst[7:0]
            if (need[s] && sb_pend(slot_reg(3'(s), fa, fc, fd), sb_v, sb_r, sb_n)) sb_hit = 1'b1;
        for (int j = 0; j < 4; j++)
            if (3'(j) < dst_n && sb_pend(fd + 8'(j), sb_v, sb_r, sb_n)) sb_hit = 1'b1;
    end
    wire [31:0] iss_em   = w_valid[cw] & guardv;
    // MEMBAR keys on the unit's owner, not the scoreboard: LD RZ leaves
    // w_sbv clear but its global access is still outstanding
    wire        iss_hz   = ASYNC && (iss_em != 32'd0) && (sb_hit || (op == OP_MEMBAR && a_own));
    // may use the global bus (valid encodings only): global / local / generic
    // LD, 0x62, ST, LD128, ST128, and global atomics. A store needs the unit
    // idle (drain); a load that is not captured runs on the blocking LSU.
    wire        iss_gmem = ASYNC && (iss_em != 32'd0) &&
                           ((is_memop && (space_code == 3'd0 || space_code == 3'd2 || space_code == 3'd4) &&
                             (mbytes != 5'd0)) ||
                            (atomic_op && space_code == 3'd0));
    wire        unit_ok  = !a_busy && (!resv_v || resv == cw);
    wire        iss_claim = (st == S_ISSUE) && !iss_hz && iss_gmem && unit_ok;
    wire        iss_uwait = (st == S_ISSUE) && !iss_hz && iss_gmem && !unit_ok;
    // wake sleepers when the unit retires a load, or when a claim that leaves
    // the unit idle (anything but an explicit-global load) gives it back
    wire        wake     = a_retire || (iss_claim && !gld_sure && resv_v);
    // unit waiters: a warp keeps its waiting ticket (w_uwait) from its first
    // refused attempt until it claims the unit, also while awake after a wake,
    // so the round-robin reservation never skips it (bounded wait: at most
    // one grant to each other waiter)
    logic [NUM_WARPS-1:0] uw_next;
    always_comb begin
        uw_next = w_uwait;
        for (int w = 0; w < NUM_WARPS; w++) if (cw == WW'(w)) begin
            if (iss_uwait) uw_next[w] = 1'b1;
            if (iss_claim) uw_next[w] = 1'b0;
        end
    end
    logic [WW-1:0] nxt_resv;              // next waiter after the last grant, round robin
    always_comb begin
        logic [WW-1:0] base;
        base = iss_claim ? cw : ulast;
        nxt_resv = '0;
        for (int i = NUM_WARPS; i >= 1; i--) begin
            int idx;
            idx = (int'(base) + i) % NUM_WARPS;
            if (uw_next[idx]) nxt_resv = idx[WW-1:0];
        end
    end
    // BAR.SYNC: a CTA is not released while the unit holds a load of one of its warps
    logic [63:0] bar_hold, rel;
    always_comb
        for (int i = 0; i < 64; i++) begin
            bar_hold[i] = a_busy && (owner[i] == owner[a_w]);
            rel[i]      = unblock[i] && !bar_hold[i];
        end

    // ------------------------------------------------------------ SRAM port muxing (comb)
    always_comb begin
        rf_en = 1'b0; rf_we = 1'b0; rf_addr = '0; rf_lane_we = 32'h0; rf_wdata = '0;
        im_en = 1'b0; im_we = 1'b0; im_addr = '0;
        sm_en = 1'b0; sm_we = 1'b0; sm_addr = '0; sm_wdata = '0; sm_be = 4'h0;
        gmem_req = 1'b0; gmem_we = 1'b0; gmem_addr = '0; gmem_wdata = '0; gmem_be = 4'h0;
        case (st)
            S_IDLE: if (imem_we) begin im_en = 1'b1; im_we = 1'b1; im_addr = imem_waddr; end
            S_CLR: begin
                if (clr_i < clr_rf_n) begin
                    rf_en = 1'b1; rf_we = 1'b1; rf_addr = clr_i[RFAW-1:0]; rf_lane_we = 32'hFFFFFFFF;
                end
                if (clr_i < {{(RFAW-SAW){1'b0}}, clr_sm_n}) begin
                    sm_en = 1'b1; sm_we = 1'b1; sm_addr = clr_i[SAW-1:0]; sm_be = 4'hF;
                end
            end
            S_FETCH: begin im_en = 1'b1; im_addr = cpc[IAW+2:3]; end
            S_WB: begin
 rf_en=1;rf_we=1;rf_addr=14'(bank_address(cw,fd+{5'd0,wj}));
                rf_lane_we = (fd + {5'd0, wj} != RZ) ? qmask : 32'h0;
                for (int l = 0; l < 32; l++) rf_wdata[l] = res[l][wj];
            end
            S_LSU: if(ls==L_WAIT && atomic_op && mspace==1)begin
 sm_en=1;sm_we=1;sm_addr=smbase[owner[cw]]+acc_addr[SAW+1:2];sm_be=15;
 // inst[11:8], not the acmd port: the port shows the async load's command while the unit owns the bus
 sm_wdata=mem_pkg::atomic32(inst[11:8],sm_rdata,lsel[2],lsel[4]);
 end else if (ls == L_ACC) begin
                if (mspace == 3'd1) begin
                    sm_en = 1'b1; sm_we = ld_st_store; sm_addr = smbase[owner[cw]] + acc_addr[SAW+1:2];
                    sm_wdata = acc_wdata; sm_be = acc_be;
                end else if (mspace == 3'd0 || mspace == 3'd2) begin
                    gmem_req = 1'b1; gmem_we = ld_st_store; gmem_addr = {acc_addr[63:2], 2'b00};
                    gmem_wdata = atomic_op?lsel[2]:acc_wdata; gmem_be = acc_be;
                end
            end
            default: ;
        endcase
        // async unit: owns the global bus while busy (the main pipeline only
        // issues global-bus accesses after a drain), takes free RF port cycles
        if (a_bus) begin
            gmem_req = 1'b1; gmem_we = 1'b0; gmem_addr = {a_acc[63:2], 2'b00};
            gmem_wdata = '0; gmem_be = a_be;
        end
        if (a_wb_go) begin
            rf_en = 1'b1; rf_we = 1'b1; rf_addr = 14'(bank_address(a_w, a_wreg));
            rf_lane_we = (a_wreg != RZ) ? a_mask : 32'h0;
            for (int l = 0; l < 32; l++) rf_wdata[l] = a_res[l][a_wj];
        end
    end

    assign cb_addr = (st == S_CONST) ? (ldc_addr + {61'd0, cidx}) : acc_addr;

    // ------------------------------------------------------------ main FSM
    assign busy = (st != S_IDLE);

    task automatic fail(input logic [7:0] code);
        err <= code; err_pc <= cpc; st <= S_FIN;
    endtask
    // not issued: PC unchanged, warp sleeps until the next wake event (unless one is now)
    task automatic replay(input logic unit_wait);
        st <= S_SCHED; inst_count <= inst_count;
        if (!wake) w_sleep[cw] <= 1'b1;
        if (ASYNC && unit_wait) w_uwait[cw] <= 1'b1;   // ticket kept until the claim
    endtask

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; done <= 1'b0; err <= 8'd0; err_pc <= 32'd0;
            w_live <= '0; w_bar <= '0; rr <= '0; inst_count <= 32'd0; cycle_count <= 32'd0;
            pend_v <= '0; ls <= L_LANE;
            w_sleep <= '0; w_uwait <= '0; w_sbv <= '0; resv_v <= 1'b0; resv <= '0; ulast <= '0;
        end else begin
            done <= 1'b0;
            if (st != S_IDLE) cycle_count <= cycle_count + 32'd1;
            if (a_retire) w_sbv[a_w] <= 1'b0;
            if (wake) begin
                w_sleep <= '0;
                resv_v  <= (uw_next != '0); resv <= nxt_resv;
            end
            case (st)
            // -------------------------------------------------------------
            S_IDLE: begin
                for (int i = 0; i < PARAM_BYTES; i++)
                    if (param_we && param_waddr == PAW'(i)) prm[i] <= param_wdata;
                if (start) begin
                    logic [31:0] nth;
                    nth = 32'(ntid_x) * 32'(ntid_y) * 32'(ntid_z);
                    c_ntx <= ntid_x; c_nty <= ntid_y; c_ntz <= ntid_z;
                    c_ncx <= nctaid_x; c_ncy <= nctaid_y; c_ncz <= nctaid_z;
                    c_smem <= smem_bytes; c_code <= code_words;
                    err <= 8'd0; inst_count <= 32'd0; cycle_count <= 32'd0;
                    cpc <= entry_pc;
                    if (nth == 0 || nth > 32'(NUM_WARPS * 32) || smem_bytes > 32'(SMEM_BYTES)
                        || code_words > 32'(IMEM_WORDS)) begin
                        err <= 8'd13; err_pc <= entry_pc; st <= S_FIN;
                    end else begin
                        c_nthreads <= nth[10:0];
                        for (int i = 0; i < NUM_WARPS; i++) begin
 int lo;lo=int'(local_w[i])*32; if(i>=nw*$countones(occupied)) lo=2048;
                            w_pc[i] <= entry_pc;
 depth[i]<=0;surviving[i]<=int'(nth)>=lo+32 ? '1 : int'(nth)>lo ? (32'd1<<(int'(nth)-lo))-1 : 0;
                            w_bar[i] <= 1'b0;
                            w_barid[i] <= 4'd0;
                            w_pred[i] <= '0;
                            w_sleep[i] <= 1'b0; w_uwait[i] <= 1'b0; w_sbv[i] <= 1'b0;
                            if (int'(nth) >= lo + 32)    begin w_valid[i] <= 32'hFFFF_FFFF; w_live[i] <= 1'b1; end
                            else if (int'(nth) > lo)     begin w_valid[i] <= (32'd1 << (int'(nth) - lo)) - 32'd1; w_live[i] <= 1'b1; end
                            else                         begin w_valid[i] <= 32'd0; w_live[i] <= 1'b0; end
                        end
                        clr_i <= '0;
 clr_rf_n<=15'(((nw*$countones(occupied)*stride+3)>>2)*4);
 clr_sm_n <= 15'(((smem_bytes+3)>>2)*$countones(occupied));
                        rr <= WW'(NUM_WARPS - 1);
                        resv_v <= 1'b0; ulast <= '0;
                        st <= S_CLR;
                    end
                end
            end
            // -------------------------------------------------------------
            S_CLR: begin
                if (clr_i >= clr_rf_n && clr_i >= {{(RFAW-SAW){1'b0}}, clr_sm_n}) st <= S_SCHED;
                else clr_i <= clr_i + 1'b1;
            end
            // -------------------------------------------------------------
            S_SCHED: begin
                if (w_live == 0) begin
                    if (!a_busy) st <= S_FIN;                 // drain loads of exited warps
                end else if (|rel) begin                      // rel == unblock when ASYNC_GLD = 0
                    if (!bar_ids_same) fail(8'd11);
                    else w_bar <= w_bar & ~rel;               // release (CTA's async load drained)
                end else if (pick_v) begin
 
                    cw <= pick; rr <= pick; cpc <= w_pc[pick];
                    st <= S_FETCH;
                end
            end
            S_FETCH: begin
                if (cpc[2:0] != 3'd0 || (cpc >> 3) >= c_code) fail(8'd10);
                else st <= S_FETCH2;
            end
            S_FETCH2: begin
                inst <= im_rdata;
                st <= S_ISSUE;
            end
            // -------------------------------------------------------------
            S_ISSUE: begin
                logic [31:0] em;
                em = w_valid[cw] & guardv;
                emask <= em;
                inst_count <= inst_count + 32'd1;
                if (iss_hz) replay(1'b0);                     // scoreboard: pending load register / MEMBAR
                else if (iss_gmem && !unit_ok) replay(1'b1);  // global bus user: unit busy / reserved
                else begin
                if (iss_claim) begin                          // unit granted to this warp
                    ulast <= cw; w_uwait[cw] <= 1'b0;
                    if (gld_sure) resv_v <= 1'b0;             // others: reservation passed on via wake
                end
                case (op)
 7'h65, OP_NOP,OP_MEMBAR,OP_YIELD:begin w_pc[cw]<=cpc+8;st<=S_MERGE;end
 7'h54:begin
  if(sp==31) fail(9);
  else begin
   saved[tos]<=w_valid[cw];resume_pc[tos]<=bra_tgt;
   depth[cw]<=sp+1'b1;rpc[above]<=bra_tgt;parent[above]<=0;
   w_pc[cw]<=cpc+8;st<=S_MERGE;
  end
 end
 7'h51:begin q<=0;st<=S_QSTART;end
 OP_BRA,7'h52,7'h53:begin
  if(op==7'h52)for(int l=0;l<32;l++)if(em[l])lr[cw][l*32+:32]<=cpc+8;
  if(op==7'h53)begin
   for(int l=0;l<32;l++)destinations[l]<=em[l]?lr[cw][l*32+:32]:cpc+8;
   remaining<=w_valid[cw];first_path<=1;st<=S_PATH;
  end else if(em==0 || em==w_valid[cw])begin
   w_pc[cw]<=em==0?cpc+8:bra_tgt;st<=S_MERGE;
  end else if(sp==0)fail(8);
  else if(sp>29)fail(9);
  else begin
   logic take_first;
   take_first=($countones(em)>=$countones(w_valid[cw]&~em));
   parent[tos]<=1;saved[tos]<=w_valid[cw];resume_pc[tos]<=rpc[tos];
   rpc[above]<=rpc[tos];parent[above]<=0;
   saved[above]<=take_first?(w_valid[cw]&~em):em;resume_pc[above]<=take_first?cpc+8:bra_tgt;
   rpc[tos+11'd2]<=rpc[tos];parent[tos+11'd2]<=0;depth[cw]<=sp+5'd2;
   w_valid[cw]<=take_first?em:(w_valid[cw]&~em);w_pc[cw]<=take_first?bra_tgt:cpc+8;st<=S_MERGE;
  end
 end
 OP_EXIT:begin
  surviving[cw]<=surviving[cw]&~em;w_valid[cw]<=w_valid[cw]&~em;
  w_pc[cw]<=cpc+8;st<=S_MERGE;
 end
                    OP_BAR: begin
                        if (em != surviving[cw]) fail(8'd7);
                        else if (fx[5:4] != 2'd0) fail(8'd1);
                        else begin
                            w_bar[cw] <= 1'b1; w_barid[cw] <= fx[3:0];
                            w_pc[cw] <= cpc + 32'd8; st <= S_MERGE;
                        end
                    end
                    7'h06,7'h07,7'h08,7'h09,7'h11,7'h12,7'h15,7'h17,7'h1a,7'h1b,7'h1c,7'h1d,7'h1e,7'h1f, 7'h20,7'h21,7'h22,7'h23,7'h24,7'h25,7'h35,7'h3c,7'h3d,7'h3e,7'h41,7'h42,7'h43,7'h63,7'h64,OP_CVTA, OP_MOV, OP_MOV32I, OP_IADD, OP_ISUB, OP_IMUL, OP_LOP, OP_SHL, OP_SHR,
                    OP_FADD, OP_FSUB, OP_FMUL, OP_FFMA, OP_FMNMX, OP_SETP: begin
                        q <= 2'd0; st <= S_QSTART;
                    end
                    OP_S2R: begin
                        if (!sr_ok) fail(8'd12);
                        else begin q <= 2'd0; st <= S_QSTART; end
                    end
                    OP_LDC: begin
                        if (ldc_oob) fail(8'd5);
                        else begin cidx <= 3'd0; st <= S_CONST; end
                    end
                    7'h62, OP_LD, OP_LD128, OP_ST, OP_ST128: begin
                        if (mbytes == 5'd0) fail(8'd9);
 else if(space_code>4)fail(8'd6);
                        else if (ld_st_store && space_code == 3'd3) fail(8'd1);
                        else begin q <= 2'd0; st <= S_QSTART; end
                    end
                    default: fail(8'd1);
                endcase
                end
            end
            // -------------------------------------------------------------
            S_CONST: begin                       // LDC: read the value byte by byte
                for (int b = 0; b < 8; b++) if (cidx == 3'(b)) cval[8*b +: 8] <= cb_data;
                if (cidx == (ldc_w64 ? 3'd7 : 3'd3)) begin q <= 2'd0; st <= S_QSTART; end
                cidx <= cidx + 3'd1;
            end
            S_QSTART: begin
                if (qmask == 32'h0) st <= S_NEXTQ;
                else begin
                    slot <= '0; rem <= need; pend_v <= '0; st <= S_RD;
                end
            end
            S_RD: begin
 for(int b=0;b<4;b++) if(pend_v[b])slot[pend_s[b]]<=bank_data[b];
 pend_s<=chosen;pend_v<=grant;rem<=rem&~consumed;
 if(rem==0)st<=S_EXEC;
            end
            // -------------------------------------------------------------
            S_EXEC: begin
                wj <= 3'd0;
                case (op)
 7'h51:begin
  for(int l=0;l<32;l++)destinations[l]<=emask[l]?slot[0][l]:cpc+8;
  remaining<=w_valid[cw];first_path<=1;st<=S_PATH;
 end
                    OP_SETP: begin
                        for (int w = 0; w < NUM_WARPS; w++) for (int t = 0; t < 32; t++) for (int pp = 0; pp < 7; pp++)
                            if (cw == WW'(w) && qmask[t] && fd[2:0] == 3'(pp))
                                w_pred[w][t][pp] <= setp_val[t];
                        st <= S_NEXTQ;
                    end
 7'h06,7'h07,7'h08,7'h09,7'h11,7'h12,7'h15,7'h17,7'h1a,7'h1b,7'h1c,7'h1d,7'h1e,7'h1f: begin
 logic [31:0] votes;
 votes=0;
 for(int l=0;l<32;l++) votes[l]=qmask[l] && (inst[10:8]==7 || cpred[l][inst[10:8]]);
 for(int l=0;l<32;l++) begin
  logic [31:0] a,c,d,outv,mask,field;
  logic [63:0] prod,pair;
  logic [4:0] peer,n,pos;
  logic lt;
  a=slot[0][l];c=slot[2][l];d=slot[4][l];pair={c,a};
  n=d[4:0];pos=c[4:0];mask=(32'd1<<n)-1;field=(a>>pos)&mask;
  lt=fx[1]?(a<c):($signed(a)<$signed(c));
  peer=c[4:0];prod=0;outv=0;
  case(op)
   7'h06:begin
    case(fx[1:0])
     1:peer=5'(l)+c[4:0];2:peer=5'(l)-c[4:0];3:peer=5'(l)^c[4:0];default:peer=c[4:0];
    endcase
    outv=qmask[peer]?slot[0][peer]:a;
   end
   7'h07:case(fx[1:0])
    0:outv=32'(votes==qmask);1:outv=32'(|votes);2:outv=32'(votes==qmask || votes==0);default:outv=votes;
   endcase
   7'h08:for(int b=0;b<4;b++)begin
    logic [4:0] sel;sel=c[b*8+:5];outv[b*8+:8]=(sel<8)?pair[sel[2:0]*8+:8]:{8{sel[4]}};
   end
   7'h09:outv=(votes[l]^inst[11])?a:c;
   7'h11:outv=a+c+{24'd0,inst[15:8]};
   7'h12:begin
    if(fx[0])prod=$signed(a)*$signed(c);else prod=a*c;
    if(fx[5:3]==2)begin prod=prod+{slot[5][l],d};outv=prod[31:0];end
    else outv=d+((fx[5:3]==1)?prod[63:32]:prod[31:0]);
   end
   7'h15:outv=(lt^fx[0])?a:c;
   7'h17:begin
    if(fx[0])prod=pair<<fx[7:2];else if(fx[1])prod=pair>>fx[7:2];else prod=$signed(pair)>>>fx[7:2];outv=prod[31:0];
   end
   7'h1a:outv=$signed(a)>>>c[4:0];
   7'h1b:outv=(fx[0] && n!=0 && field[n-1])?(field|~mask):field;
   7'h1c:outv=(d&~(mask<<pos))|((a&mask)<<pos);
   7'h1d:outv=$countones(a);
   7'h1e:for(int k=0;k<32;k++)outv[k]=a[31-k];
   default:outv=a[31]?(-a):a;
  endcase
  res[l][0]<=outv;res[l][1]<=prod[63:32];
 end
 nwr<=(op==7'h12 && fx[5:3]==2)?2:1;st<=S_WB;
end
7'h41,7'h42,7'h43:begin
 for(int l=0;l<32;l++)begin
  logic pa,pc,ps,v;
  pa=(fa[2:0]==7)||cpred[l][fa[2:0]];
  pc=(fc[2:0]==7)||cpred[l][fc[2:0]];
  ps=(inst[12:10]==7)||cpred[l][inst[12:10]];
  if(op==7'h41)v=lcmp[l];else if(op==7'h43)v=ps?pa:pc;
  else case(fx[1:0])0:v=pa&pc;1:v=pa|pc;2:v=pa^pc;default:v=~pa;endcase
  if(qmask[l] && fd[2:0]!=7)w_pred[cw][l][fd[2:0]]<=v;
 end
 st<=S_NEXTQ;
end
7'h21,7'h22:begin
 for(int l=0;l<32;l++)begin
  quotient[l]<=slot[0][l][31]?-slot[0][l]:slot[0][l];
  denom[l]<=slot[2][l][31]?-slot[2][l]:slot[2][l];remainder[l]<=0;
 end
 div_cycle<=1;st<=S_DIV;
end
7'h20,7'h23,7'h24,7'h25,7'h35,7'h3c,7'h3d,7'h3e:begin
 for(int l=0;l<32;l++)begin
  logic [31:0] a,c,v,d;
  a=slot[0][l];c=slot[2][l];d=slot[4][l];v=0;
  case(op)
   7'h20:v=-a;
   7'h23:for(int k=0;k<32;k++)v[k]=imm32[{3'b0,c[k],a[k]}];
   7'h24:v=(32'd1<<a[4:0])-1;
   7'h25:begin
    v=32;
    for(int k=0;k<32;k++)if(a[k])v=(fx[1:0]==1)?31-k:k;
    if(fx[1:0]==2)for(int k=31;k>=0;k--)if(a[k])v=k;
   end
   7'h35:begin v={32{lcmp[l]}};case(inst[9:8])0:v=v&d;1:v=v|d;2:v=v^d;default:v=v;endcase end
   7'h3c:v=a&32'h7fffffff;
   7'h3d:v=a^32'h80000000;
   default:v=lcmp[l]?d:a;
  endcase
  res[l][0]<=v;
 end
 nwr<=1;st<=S_WB;
end
7'h63,7'h64:begin
 if(space_code>1 || (mwidth!=4 && mwidth!=5) || inst[11:8]>11 || (op==7'h64 && fd!=RZ))fail(2);
 else begin ls<=L_LANE;ll<=0;st<=S_LSU;end
end
OP_CVTA: begin
  for(int l=0;l<32;l++)begin
   logic [63:0] val,base;
   val={slot[1][l],slot[0][l]}+((fc==RZ)?64'b0:{slot[3][l],slot[2][l]});
   base=(space_code==1)?shbase:(space_code==2)?lbase(5'(l)):(space_code==3)?CON:0;
   {res[l][1],res[l][0]}<=fx[3]?val-base:val+base;
  end
  nwr<=2;st<=S_WB;
 end
                    OP_S2R: begin
                        for (int l = 0; l < 32; l++) begin res[l][0] <= sr0[l]; res[l][1] <= srhi[l]; end
                        nwr <= sr_wide ? 3'd2 : 3'd1; st <= S_WB;
                    end
                    OP_LDC: begin
                        for (int l = 0; l < 32; l++) begin res[l][0] <= cval[31:0]; res[l][1] <= cval[63:32]; end
                        nwr <= ldc_w64 ? 3'd2 : 3'd1; st <= S_WB;
                    end
                    7'h62, OP_LD, OP_LD128, OP_ST, OP_ST128: begin
                        if (a_cap) begin        // handed to the async unit
                            w_sbv[cw] <= (fd != RZ); w_sbr[cw] <= fd; w_sbn[cw] <= mwords;
                            st <= S_NEXTQ;
                        end else begin
                            ls <= L_LANE; ll <= 5'd0; st <= S_LSU;
                        end
                    end
                    default: begin
                        for (int l = 0; l < 32; l++) begin res[l][0] <= lr0[l]; res[l][1] <= lr1[l]; end
                        if ((op == OP_MOV32I && ix[0]) || ((op == OP_IADD || op == OP_ISUB) && fx[2:0] == 3'd6)
                            || (op == OP_IMUL && fx[5:3] == 3'd2)) nwr <= 3'd2;
                        else nwr <= 3'd1;
                        st <= S_WB;
                    end
                endcase
            end
            // -------------------------------------------------------------
            S_LSU: begin
                case (ls)
                    L_LANE: begin
                        if (!qmask[ll]) begin
                            if (ll == 5'd31) ls <= L_DONE; else ll <= ll + 5'd1;
                        end else begin
                            laddr <= (mspace==2)?local_phys:lane_addr; lj <= 3'd0; lk <= 2'd0; lword <= 32'd0;
 if(atomic_op && lane_addr[1:0]!=0)fail(4);else if(flat_op && (effective[63:42]!=0))fail(8'd6);
 else if(mspace==2 && lane_addr>64'd524288-64'(mbytes))fail(8'd6);
 else if(mspace==0 && lane_addr>64'h180000000-64'(mbytes))fail(8'd6);
 else if(mspace==3 && (ld_st_store || lane_addr>64'd69632-64'(mbytes)))fail(8'd5);
 else                             if (mspace == 3'd1 && (lane_addr[63:32] != 0 ||
                                {32'd0, lane_addr[31:0]} + {59'd0, mbytes} > {32'd0, c_smem})) fail(8'd4);
                            else if (mspace == 3'd3 && lane_addr + {59'd0, mbytes} > 64'd69632) fail(8'd5);
                            else ls <= L_CHUNK;
                        end
                    end
                    L_CHUNK: begin
                        if (lj == mwords) begin
                            if (ll == 5'd31) ls <= L_DONE; else begin ll <= ll + 5'd1; ls <= L_LANE; end
                        end else begin
                            lk <= 2'd0; lword <= 32'd0;
                            ls <= L_ACC;
                        end
                    end
                    L_ACC, L_WAIT: begin
                        // shared: L_ACC issues the SRAM access, L_WAIT takes its data;
                        // global: L_ACC holds the request until gmem_ack (data valid with ack)
                        logic        fin;
                        logic [31:0] rd;
                        logic [31:0] v;
                        fin = 1'b0; rd = 32'd0;
                        if (mspace == 3'd1) begin
                            if (ls == L_ACC) ls <= L_WAIT;
                            else begin fin = 1'b1; rd = sm_rdata; end
                        end else if (mspace == 3'd3) begin       // const bank: byte port
                            fin = 1'b1; rd = {4{cb_data}};
                        end else if (gmem_ack) begin
                            fin = 1'b1; rd = gmem_rdata;
                        end
                        if (fin) begin
                            v = lword;
                            if (word_acc) v = rd; else v[8*lk +: 8] = rd[8*acc_addr[1:0] +: 8];
                            if (word_acc || {1'b0, lk} + 3'd1 == csize) begin
                                for (int l = 0; l < 32; l++) for (int j = 0; j < 4; j++)
                                    if (!ld_st_store && ll == 5'(l) && lj == 3'(j)) res[l][j] <= (j == 0) ? extend(v, mwidth) : v;
                                lj <= lj + 3'd1; ls <= L_CHUNK;
                            end else begin
                                lword <= v; lk <= lk + 2'd1; ls <= L_ACC;
                            end
                        end
                    end
                    default: begin   // L_DONE
                        nwr <= mwords;
                        wj <= 3'd0;
                        st <= (ld_st_store || fd == RZ) ? S_NEXTQ : S_WB;
                    end
                endcase
            end
            // -------------------------------------------------------------
            S_WB: begin
                if (wj + 3'd1 >= nwr || nwr == 3'd0) st <= S_NEXTQ;
                wj <= wj + 3'd1;
            end
            S_NEXTQ: begin
                begin
                    w_pc[cw] <= cpc + 32'd8;
                    st <= S_MERGE;


                end
            end
 S_DIV:begin
 div_cycle<=div_cycle+1'b1;
 if(div_cycle<=16)begin
  for(int l=0;l<32;l++)begin
   logic [31:0] qq,rrr;
   qq=quotient[l];rrr=remainder[l];
   for(int step=0;step<2;step++)begin
    rrr={rrr[30:0],qq[31]};qq=qq<<1;
    if(rrr>=denom[l])begin rrr=rrr-denom[l];qq[0]=1;end
   end
   quotient[l]<=qq;remainder[l]<=rrr;
  end
 end else if(div_cycle==19)begin
  for(int l=0;l<32;l++)begin
   if(denom[l]==0)res[l][0]<=(op==7'h21)?0:slot[0][l];
   else if(op==7'h21)res[l][0]<=(slot[0][l][31]^slot[2][l][31])?-quotient[l]:quotient[l];
   else res[l][0]<=slot[0][l][31]?-remainder[l]:remainder[l];
  end
  nwr<=1;st<=S_WB;
 end
end
S_PATH:begin
 logic [31:0] target,group;
 target='1;group=0;
 for(int l=0;l<32;l++)if(remaining[l] && destinations[l]<target)target=destinations[l];
 for(int l=0;l<32;l++)group[l]=remaining[l] && destinations[l]==target;
 if(target[2:0]!=0)fail(5);
 else if(first_path && group==remaining)begin w_pc[cw]<=target;st<=S_MERGE;end
 else if(sp==0)fail(8);
 else if(sp==31)fail(9);
 else begin
  if(first_path)begin parent[tos]<=1;saved[tos]<=w_valid[cw];resume_pc[tos]<=rpc[tos];end
  first_path<=0;depth[cw]<=sp+1'b1;rpc[above]<=rpc[tos];parent[above]<=0;
  remaining<=remaining&~group;
  if(group!=remaining)begin saved[above]<=group;resume_pc[above]<=target;end
  else if($countones(group)<$countones(saved[tos]))begin
   w_pc[cw]<=resume_pc[tos];w_valid[cw]<=saved[tos];saved[tos]<=group;resume_pc[tos]<=target;st<=S_MERGE;
  end else begin w_pc[cw]<=target;w_valid[cw]<=group;st<=S_MERGE;end
 end
 end
 S_MERGE:begin
 if(surviving[cw]==0)begin w_live[cw]<=0;st<=S_SCHED;end
 else if(sp!=0 && (w_valid[cw]==0 || (!parent[tos] && w_pc[cw]==rpc[tos]) || (parent[tos] && cpc==rpc[tos])))begin
  depth[cw]<=sp-1'b1;w_valid[cw]<=saved[below]&surviving[cw];
  if(sp!=1) w_pc[cw]<=resume_pc[below];
  if(sp==1 || (parent[below] && |(saved[below]&surviving[cw])))st<=S_SCHED;
 end else st<=S_SCHED;
 end
            // -------------------------------------------------------------
            S_FIN: begin
                w_live <= '0;
                if (!a_busy) begin done <= 1'b1; st <= S_IDLE; end
            end
            default: st <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ async unit FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            as <= A_IDLE;
        end else begin
            case (as)
            A_IDLE: if (a_cap) begin
                a_w <= cw; a_fd <= fd; a_mw <= mwidth; a_nw <= mwords; a_cs <= csize;
                a_acmd <= inst[11:8];
                a_mask <= qmask; a_rem <= qmask; a_addr <= lane_addr_v;
                as <= A_NEXT;
            end
            A_NEXT: begin                        // start the first active lane
                a_l <= a_nxt; a_j <= 3'd0; a_k <= 2'd0; a_word <= 32'd0;
                for (int l = 0; l < 32; l++) if (a_nxt == 5'(l)) a_rem[l] <= 1'b0;
                as <= a_abort ? A_IDLE : A_ACC;
            end
            A_ACC: if (gmem_ack) begin           // request held until ack, data with ack
                logic [31:0] v;
                v = a_word;
                if (a_wacc) v = gmem_rdata; else v[8*a_k +: 8] = gmem_rdata[8*a_acc[1:0] +: 8];
                if (a_wacc || {1'b0, a_k} + 3'd1 == a_cs) begin      // chunk complete
                    for (int l = 0; l < 32; l++) for (int j = 0; j < 4; j++)
                        if (a_l == 5'(l) && a_j == 3'(j)) a_res[l][j] <= (j == 0) ? extend(v, a_mw) : v;
                    a_k <= 2'd0; a_word <= 32'd0;
                    if (a_j + 3'd1 == a_nw) begin                    // lane complete
                        a_j <= 3'd0;
                        if (a_rem == 32'd0) begin a_wj <= 3'd0; as <= A_WB; end
                        else begin                                   // next lane, back to back
                            a_l <= a_nxt;
                            for (int l = 0; l < 32; l++) if (a_nxt == 5'(l)) a_rem[l] <= 1'b0;
                        end
                    end else a_j <= a_j + 3'd1;
                end else begin
                    a_word <= v; a_k <= a_k + 2'd1;
                end
                if (a_abort) as <= A_IDLE;
            end
            default: begin                       // A_WB
                if (a_abort || a_retire) as <= A_IDLE;
                else if (a_wb_go) a_wj <= a_wj + 3'd1;
            end
            endcase
        end
    end

`ifndef SYNTHESIS
    // the two global-bus masters and the two RF writers never collide
    always_ff @(posedge clk or negedge rst_n) if (rst_n) begin
        if (a_busy && st == S_LSU && ls == L_ACC && (mspace == 3'd0 || mspace == 3'd2))
            $fatal(1, "core_grid_async: main LSU used the global bus while the async unit is busy");
        if (a_cap && a_busy) $fatal(1, "core_grid_async: async capture while busy");
        if (a_wb_go && !rf_free) $fatal(1, "core_grid_async: async writeback without a free RF port");
    end
`endif

endmodule
