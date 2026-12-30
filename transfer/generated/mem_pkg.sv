// mem_pkg.sv -- shared types of the chip16 memory hierarchy (L1D / NoC / L2 / DRAM).
//
// Packet = 1 header flit + nd data flits, 8-byte flit payload (spec 04 §8).
//   RD  (NSM->MP): header only, one 32 B sector (saddr = A[35:5]).
//   WR  (NSM->MP): header + nd (1..4) data flits for dwords dw..dw+nd-1 of the
//                  sector; each data flit carries an 8-bit byte enable sideband.
//   RSP (MP->NSM): header + 4 data flits (the whole sector).
// Header payload bits:
//   [1:0] type  [5:2] nsm (src of REQ / dst of RSP)  [10:6] subid (L1 MSHR index)
//   [12:11] dw  [15:13] nd  [46:16] saddr  [49:47] mp  [50] slice
package mem_pkg;
    localparam logic [1:0] T_RD = 2'd0, T_WR = 2'd1, T_RSP = 2'd2;

    typedef struct packed {
        logic [1:0]   typ;
        logic [3:0]   nsm;
        logic [4:0]   subid;
        logic [1:0]   dw;
        logic [2:0]   nd;
        logic [30:0]  saddr;
        logic [2:0]   mp;
        logic         sl;
        logic [255:0] data;
        logic [31:0]  be;
    } pkt_t;

    typedef struct packed {
        logic        head;
        logic        tail;
        logic [7:0]  be;
        logic [63:0] data;
    } flit_t;

    function automatic logic [63:0] hdr_pack(input pkt_t p);
        logic [63:0] h;
        h = '0;
        h[1:0] = p.typ; h[5:2] = p.nsm; h[10:6] = p.subid; h[12:11] = p.dw;
        h[15:13] = p.nd; h[46:16] = p.saddr; h[49:47] = p.mp; h[50] = p.sl;
        return h;
    endfunction

    function automatic pkt_t hdr_unpack(input logic [63:0] h);
        pkt_t p;
        p = '0;
        p.typ = h[1:0]; p.nsm = h[5:2]; p.subid = h[10:6]; p.dw = h[12:11];
        p.nd = h[15:13]; p.saddr = h[46:16]; p.mp = h[49:47]; p.sl = h[50];
        return p;
    endfunction

    // DRAM-side request/response (L2 slice <-> channel controller)
    typedef struct packed {
        logic         we;
        logic [30:0]  saddr;
        logic [255:0] data;
        logic [6:0]   tag;      // {slice, MSHR index}
    } dreq_t;

    typedef struct packed {
        logic [6:0]   tag;
        logic [255:0] data;
    } drsp_t;
function automatic logic [31:0] atomic32(input logic [3:0] cmd,input logic [31:0] oldv,arg,compare);
 case(cmd)
 0:atomic32=arg;
 1:atomic32=oldv+arg;
 2:atomic32=($signed(oldv)<$signed(arg))?oldv:arg;
 3:atomic32=($signed(oldv)>$signed(arg))?oldv:arg;
 4:atomic32=(oldv<arg)?oldv:arg;
 5:atomic32=(oldv>arg)?oldv:arg;
 6:atomic32=(oldv>=arg)?0:oldv+1;
 7:atomic32=(oldv==0||oldv>arg)?arg:oldv-1;
 8:atomic32=(oldv==compare)?arg:oldv;
 9:atomic32=oldv&arg;
 10:atomic32=oldv|arg;
 11:atomic32=oldv^arg;
 default:atomic32=oldv;
 endcase
endfunction
endpackage
