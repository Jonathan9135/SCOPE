// Experimental 3..10 warp controller. No change to the sleep or ticket state.
module ctrl #(
    parameter integer W = 6
) (
    input  wire clk, rst_n, start, claim,
    input  wire [2:0] launch_hint, input wire received, input wire [31:0] datum, input wire [1:0] kind, input wire [2:0] claimant, input wire [4:0] lane,
    input  wire [3:0] total,
    input  wire token_v, busy,
    input  wire [W-1:0] token, active_id, pointer,
    input  wire [9:0] queued,
    output wire [9:0] useful,
    output wire [3:0] preferred,
    input  wire [9:0] ready, pending,
    input  wire [W-1:0] rr_pick, cyclic_reservation,
    output wire [W-1:0] selected, reservation,
    output wire [3:0] head
);
reg [4:0] code;
reg [23:0] row;
always @(posedge clk or negedge rst_n)
 if(!rst_n) code<=31; else if(start) code<=launch_hint;
always @* case(code)
0:row=24'h315420;
1:row=24'h315240;
2:row=24'h314250;
3:row=24'h315042;
4:row=24'h312054;
5:row=24'h310425;
default:row=24'hffffff;endcase
wire menu=code<6;
reg [5:0] taken;
reg a,b;
wire first=taken==0;
wire l=(32'h739ce7 >> lane)&1;
wire r=(32'h1ce739c >> lane)&1;
always @(posedge clk or negedge rst_n) begin
 if(!rst_n) begin taken<=0;a<=0;b<=0;end
 else if(start) begin taken<=0;a<=0;b<=0;end
 else begin
  if(claim && taken!=63) taken[claimant]<=1;
  if(received && ((datum^32'hbed920e7)&32'h80180001)!=0) begin
   if((active_id==0 && r)||(active_id==2 && l)) a<=1;
   if((active_id==2 && r)||(active_id==4 && l)) b<=1;
  end
 end
end
wire [15:0] rem={10'd0,~taken};
wire [15:0] free_id=rem & ~{6'd0,queued};
reg [3:0] pick,prep;
always @* begin pick=15;case(code)
0:pick=rem[0]?4'd0:rem[2]?4'd2:rem[4]?4'd4:rem[5]?4'd5:rem[1]?4'd1:rem[3]?4'd3:4'd15;
1:pick=rem[0]?4'd0:rem[4]?4'd4:rem[2]?4'd2:rem[5]?4'd5:rem[1]?4'd1:rem[3]?4'd3:4'd15;
2:pick=rem[0]?4'd0:rem[5]?4'd5:rem[2]?4'd2:rem[4]?4'd4:rem[1]?4'd1:rem[3]?4'd3:4'd15;
3:pick=rem[2]?4'd2:rem[4]?4'd4:rem[0]?4'd0:rem[5]?4'd5:rem[1]?4'd1:rem[3]?4'd3:4'd15;
4:pick=rem[4]?4'd4:rem[5]?4'd5:rem[0]?4'd0:rem[2]?4'd2:rem[1]?4'd1:rem[3]?4'd3:4'd15;
5:pick=rem[5]?4'd5:rem[2]?4'd2:rem[4]?4'd4:rem[0]?4'd0:rem[1]?4'd1:rem[3]?4'd3:4'd15;
endcase
end
always @* begin prep=15;case(code)
0:prep=free_id[0]?4'd0:free_id[2]?4'd2:free_id[4]?4'd4:free_id[5]?4'd5:free_id[1]?4'd1:free_id[3]?4'd3:4'd15;
1:prep=free_id[0]?4'd0:free_id[4]?4'd4:free_id[2]?4'd2:free_id[5]?4'd5:free_id[1]?4'd1:free_id[3]?4'd3:4'd15;
2:prep=free_id[0]?4'd0:free_id[5]?4'd5:free_id[2]?4'd2:free_id[4]?4'd4:free_id[1]?4'd1:free_id[3]?4'd3:4'd15;
3:prep=free_id[2]?4'd2:free_id[4]?4'd4:free_id[0]?4'd0:free_id[5]?4'd5:free_id[1]?4'd1:free_id[3]?4'd3:4'd15;
4:prep=free_id[4]?4'd4:free_id[5]?4'd5:free_id[0]?4'd0:free_id[2]?4'd2:free_id[1]?4'd1:free_id[3]?4'd3:4'd15;
5:prep=free_id[5]?4'd5:free_id[2]?4'd2:free_id[4]?4'd4:free_id[0]?4'd0:free_id[1]?4'd1:free_id[3]?4'd3:4'd15;
endcase
if(!first&&free_id[3])prep=3;if(!first&&free_id[1])prep=1;
end
assign head=a&&rem[1]?1:b&&rem[3]?3:pick;
assign preferred=prep;
    wire [15:0] permitted = {6'd0,ready};
    wire [15:0] eligible = {6'd0,pending};
    wire [W-1:0] eager = permitted[preferred] ? {{(W-4){1'b0}},preferred} : rr_pick;
    assign reservation = menu && eligible[head] ? {{(W-4){1'b0}},head} : cyclic_reservation;
    assign useful = ready & ~queued & ~(busy ? (10'd1 << active_id) : 10'd0);
    reg [W-1:0] useful_pick;
    always @* begin
        useful_pick = rr_pick;
        for (integer i=9; i>=0; i=i-1)
            if (useful[i]) useful_pick = i[W-1:0];
        for (integer j=9; j>=0; j=j-1)
            if (useful[j] && j[W-1:0]>pointer) useful_pick = j[W-1:0];
    end
    // Pending tickets are persistent. Prepare the head exactly once before wake.
    wire [15:0] admitted = {6'd0,queued};
    wire prepare = permitted[preferred] && !admitted[preferred];
    assign selected = !menu ? rr_pick : first ? eager :
                      (token_v && permitted[token[3:0]]) ? token :
                      prepare ? {{(W-4){1'b0}},preferred} : useful_pick;
endmodule
// One-CTA command boundary. Inputs are post-update masks and physical IDs.
// M=0 selects the runtime interface for m in {3,4,6,8,10}.
module slice #(
    parameter integer MODE=3,
    parameter integer M=6,
    parameter integer N=(M==0 ? 10 : M),
    parameter integer B=3,
    parameter integer P=$clog2(N)
)(
    input wire clk,rst_n,start,take,claim,
    input wire [B-1:0] launch_hint,
    input wire [3:0] runtime_n, input wire received, input wire [31:0] datum, input wire [1:0] kind, input wire [2:0] claimant, input wire [4:0] lane,
    input wire [N-1:0] ready,pending,queued,
    input wire [P-1:0] owner,token,active_id,
    input wire token_v,busy,
    output wire [P-1:0] chosen,reserved,
    output wire valid,waiting
);
    function automatic [P-1:0] cyclic(input [N-1:0] mask,input [P-1:0] base);
        integer i;
        reg [P-1:0] first_id,following;
        begin
            first_id=0;
            following=0;
            for(i=N-1;i>=0;i=i-1) begin
                if(mask[i]) first_id=i[P-1:0];
                if(mask[i] && i[P-1:0]>base) following=i[P-1:0];
            end
            cyclic=(following!=0) ? following : first_id;
        end
    endfunction
    wire [3:0] total=(M==0) ? runtime_n : M[3:0];
    wire [7:0] hint7={{(8-B){1'b0}},launch_hint};
    reg [P-1:0] pointer;
    assign valid=|ready;
    assign waiting=|pending;
    wire [P-1:0] rr=cyclic(ready,pointer);
    wire [P-1:0] fallback=cyclic(pending,owner);
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) pointer<={P{1'b1}};
        else if(start) pointer<={P{1'b1}};
        else if(take && valid) pointer<=chosen;
    end
    wire [9:0] ready10={{(10-N){1'b0}},ready};
    wire [9:0] pending10={{(10-N){1'b0}},pending};
    wire [9:0] queued10={{(10-N){1'b0}},queued};
    wire [3:0] tok={{(4-P){1'b0}},token};
    wire [3:0] act={{(4-P){1'b0}},active_id};
    wire [3:0] base={{(4-P){1'b0}},pointer};
    wire [3:0] pick={{(4-P){1'b0}},rr};
    wire [3:0] nxt={{(4-P){1'b0}},fallback};
    generate
        if(MODE==0) begin
            assign chosen=rr;
            assign reserved=fallback;
        end else if(MODE==2) begin
            // No order or launch preference. A ready reservation takes precedence.
            wire [N-1:0] useful=ready & ~queued & ~(busy ? ({{(N-1){1'b0}},1'b1} << active_id) : {N{1'b0}});
            wire [15:0] permitted={{(16-N){1'b0}},ready};
            wire [P-1:0] work=cyclic(useful,pointer);
            assign chosen=(token_v && permitted[tok]) ? token : (|useful) ? work : rr;
            assign reserved=fallback;
        end else begin
            wire [3:0] grant4,resv4,head4,pref4;
            wire [9:0] productive;
            ctrl #(.W(4)) u(clk,rst_n,start,claim,launch_hint,received,datum,kind,claimant,lane,total,token_v,busy,tok,act,base,queued10,productive,pref4,ready10,pending10,pick,nxt,grant4,resv4,head4);
            assign chosen=grant4[P-1:0];
            assign reserved=resv4[P-1:0];
        end
    endgenerate
endmodule
