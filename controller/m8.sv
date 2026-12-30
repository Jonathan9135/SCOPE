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
reg [2:0] claims;
wire first=claims==0;
wire left_hit=(32'h00739ce7 >> lane)&1;
wire right_hit=(32'h01ce739c >> lane)&1;
reg [3:0] h,alt;
reg [4:0] next_code;
reg detect;
always @* begin
 h=15;alt=15;next_code=code;detect=0;
 case(code)
 0: case(claims)
  0: h=0;
  1: h=1;
  2: h=2;
  3: h=3;
  4: h=4;
  5: h=5;
 endcase
 1: case(claims)
  0: h=2;
  1: begin h=3;alt=1;detect=left_hit;next_code=6;end
  2: h=4;
  3: h=0;
  4: h=1;
  5: h=5;
 endcase
 2: case(claims)
  0: h=3;
  1: begin h=0;alt=0;detect=right_hit;next_code=7;end
  2: h=2;
  3: h=1;
  4: h=4;
  5: h=5;
 endcase
 3: case(claims)
  0: h=5;
  1: begin h=0;alt=4;detect=left_hit;next_code=8;end
  2: h=1;
  3: h=2;
  4: h=3;
  5: h=4;
 endcase
 4: case(claims)
  0: h=2;
  1: begin h=3;alt=1;detect=left_hit;next_code=9;end
  2: h=5;
  3: h=4;
  4: h=1;
  5: h=0;
 endcase
 5: case(claims)
  0: h=3;
  1: begin h=0;alt=4;detect=right_hit;next_code=10;end
  2: h=2;
  3: h=5;
  4: begin h=1;alt=4;detect=left_hit;next_code=11;end
  5: h=4;
 endcase
 6: case(claims)
  0: h=2;
  1: h=1;
  2: h=3;
  3: h=4;
  4: h=0;
  5: h=5;
 endcase
 7: case(claims)
  0: h=3;
  1: h=0;
  2: begin h=4;alt=1;detect=right_hit;next_code=12;end
  3: h=2;
  4: h=1;
  5: h=5;
 endcase
 8: case(claims)
  0: h=5;
  1: h=4;
  2: h=0;
  3: h=1;
  4: h=2;
  5: h=3;
 endcase
 9: case(claims)
  0: h=2;
  1: h=1;
  2: h=5;
  3: begin h=3;alt=4;detect=left_hit;next_code=13;end
  4: h=4;
  5: h=0;
 endcase
 10: case(claims)
  0: h=3;
  1: h=4;
  2: h=5;
  3: h=0;
  4: begin h=2;alt=1;detect=right_hit;next_code=14;end
  5: h=1;
 endcase
 11: case(claims)
  0: h=3;
  1: h=0;
  2: h=2;
  3: h=5;
  4: h=4;
  5: h=1;
 endcase
 12: case(claims)
  0: h=3;
  1: h=0;
  2: h=1;
  3: h=4;
  4: h=2;
  5: h=5;
 endcase
 13: case(claims)
  0: h=2;
  1: h=1;
  2: h=5;
  3: h=4;
  4: h=3;
  5: h=0;
 endcase
 14: case(claims)
  0: h=3;
  1: h=4;
  2: h=5;
  3: h=0;
  4: h=1;
  5: h=2;
 endcase
 endcase
end
wire nonblank=|((datum^32'hbed920e7)&32'hffffffff);
always @(posedge clk or negedge rst_n) begin
 if(!rst_n)begin code<=31;claims<=0;end
 else if(start)begin code<=launch_hint<6 ? launch_hint : 31;claims<=0;end
 else begin
  if(received && nonblank && detect)code<=next_code;
  if(claim && claims<6)claims<=claims+1;
 end
end
wire menu=code<15;
assign head=h;
wire [15:0] fresh={6'd0,ready&~queued};
assign preferred=fresh[alt]?alt:h;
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
