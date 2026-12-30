// One six-warp experiment. The high tag offsets identify separate table arms.
module menu_fixed #(
    parameter integer W = 6
) (
    input  wire clk, rst_n, start, claim,
    input wire [W-1:0] claimant,
    input wire observed, input wire [4:0] lane, input wire [31:0] data_word,
    input  wire [7:0] launch_hint,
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

    reg [2:0] word_reg;
    reg [5:0] taken;
    reg accumulator, answer;
    reg [31:0] config_row;
    always @* begin
        case (word_reg)
            3'd0: config_row=32'h21510432;
            3'd1: config_row=32'hff210543;
            3'd2: config_row=32'hff521043;
            3'd3: config_row=32'h21103245;
            3'd4: config_row=32'hff321405;
            3'd5: config_row=32'hff432510;
            3'd6: config_row=32'h21541320;
            3'd7: config_row=32'h21410352;
            default: config_row=32'hffffffff;
        endcase
    end
    wire [3:0] owner=config_row[31:28];
    wire [3:0] neighbor=config_row[27:24];
    wire [23:0] priority_ids=config_row[23:0];
    wire menu=(total==6 && priority_ids[3:0]!=4'd15);
    wire first=taken==0;
    wire [15:0] remaining={10'b0,~taken};
    wire [15:0] clean_id=remaining & ~{6'd0,queued};
    wire watched=observed && owner==4'd2 && active_id[3:0]==4'd2 && lane<25;
    wire in_region=((lane%5)<=2);
    wire evidence_bit=in_region && data_word!=32'h00000000;
    // Do not expose the result to priority selection before the last image lane.
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            word_reg<='1; taken<=0; accumulator<=0; answer<=0;
        end else if(start) begin
            word_reg<=launch_hint[2:0]; taken<=0; accumulator<=0; answer<=0;
        end else begin
            if(claim && taken!=6'd63) taken[claimant[2:0]]<=1'b1;
            if(watched) begin
                accumulator<=accumulator | evidence_bit;
                if(lane==24) answer<=accumulator | evidence_bit;
            end
        end
    end
    reg [3:0] next_id,prep;
    always @* begin
        next_id=4'd15; prep=4'd15;
        for(integer i=5;i>=0;i=i-1) begin
            if(remaining[priority_ids[4*i+:4]]) next_id=priority_ids[4*i+:4];
            if(clean_id[priority_ids[4*i+:4]]) prep=priority_ids[4*i+:4];
        end
        if(!first && clean_id[neighbor]) prep=neighbor;
    end
    assign head=(answer && remaining[neighbor]) ? neighbor : next_id;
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
            if (useful[j] && j>int'(pointer)) useful_pick = j[W-1:0];
    end
    // Pending tickets are persistent. Prepare the head exactly once before wake.
    wire [15:0] admitted = {6'd0,queued};
    wire prepare = permitted[preferred] && !admitted[preferred];
    assign selected = !menu ? rr_pick : first ? eager :
                      (token_v && permitted[token[3:0]]) ? token :
                      prepare ? {{(W-4){1'b0}},preferred} : useful_pick;
endmodule

// One six-warp experiment. The high tag offsets identify separate table arms.
module menu_muted #(
    parameter integer W = 6
) (
    input  wire clk, rst_n, start, claim,
    input wire [W-1:0] claimant,
    input wire observed, input wire [4:0] lane, input wire [31:0] data_word,
    input  wire [7:0] launch_hint,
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

    reg [2:0] word_reg;
    reg [5:0] taken;
    reg accumulator, answer;
    reg [31:0] config_row;
    always @* begin
        case (word_reg)
            3'd0: config_row=32'h21510432;
            3'd1: config_row=32'hff210543;
            3'd2: config_row=32'hff521043;
            3'd3: config_row=32'h21103245;
            3'd4: config_row=32'hff321405;
            3'd5: config_row=32'hff432510;
            3'd6: config_row=32'h21541320;
            3'd7: config_row=32'h21410352;
            default: config_row=32'hffffffff;
        endcase
    end
    wire [3:0] owner=config_row[31:28];
    wire [3:0] neighbor=config_row[27:24];
    wire [23:0] priority_ids=config_row[23:0];
    wire menu=(total==6 && priority_ids[3:0]!=4'd15);
    wire first=taken==0;
    wire [15:0] remaining={10'b0,~taken};
    wire [15:0] clean_id=remaining & ~{6'd0,queued};
    wire watched=observed && owner==4'd2 && active_id[3:0]==4'd2 && lane<25;
    wire in_region=((lane%5)<=2);
    wire evidence_bit=in_region && data_word!=32'h00000000;
    // Do not expose the result to priority selection before the last image lane.
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            word_reg<='1; taken<=0; accumulator<=0; answer<=0;
        end else if(start) begin
            word_reg<=launch_hint[2:0]; taken<=0; accumulator<=0; answer<=0;
        end else begin
            if(claim && taken!=6'd63) taken[claimant[2:0]]<=1'b1;
            if(watched) begin
                accumulator<=accumulator | evidence_bit;
                if(lane==24) answer<=accumulator | evidence_bit;
            end
        end
    end
    reg [3:0] next_id,prep;
    always @* begin
        next_id=4'd15; prep=4'd15;
        for(integer i=5;i>=0;i=i-1) begin
            if(remaining[priority_ids[4*i+:4]]) next_id=priority_ids[4*i+:4];
            if(clean_id[priority_ids[4*i+:4]]) prep=priority_ids[4*i+:4];
        end
        if(!first && clean_id[neighbor]) prep=neighbor;
    end
    assign head=(1'b0 && remaining[neighbor]) ? neighbor : next_id;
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
            if (useful[j] && j>int'(pointer)) useful_pick = j[W-1:0];
    end
    // Pending tickets are persistent. Prepare the head exactly once before wake.
    wire [15:0] admitted = {6'd0,queued};
    wire prepare = permitted[preferred] && !admitted[preferred];
    assign selected = !menu ? rr_pick : first ? eager :
                      (token_v && permitted[token[3:0]]) ? token :
                      prepare ? {{(W-4){1'b0}},preferred} : useful_pick;
endmodule

// One six-warp experiment. The high tag offsets identify separate table arms.
module menu_static #(
    parameter integer W = 6
) (
    input  wire clk, rst_n, start, claim,
    input wire [W-1:0] claimant,
    input wire observed, input wire [4:0] lane, input wire [31:0] data_word,
    input  wire [7:0] launch_hint,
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

    reg [3:0] word_reg;
    reg [5:0] taken;
    reg accumulator, answer;
    reg [31:0] config_row;
    always @* begin
        case (word_reg)
            4'd0: config_row=32'hff543210;
            4'd1: config_row=32'hff054321;
            4'd2: config_row=32'hff154032;
            4'd3: config_row=32'hff251043;
            4'd4: config_row=32'hff105432;
            4'd5: config_row=32'hff342105;
            4'd6: config_row=32'hff403521;
            4'd7: config_row=32'hff410532;
            4'd8: config_row=32'hff321054;
            4'd9: config_row=32'hff305421;
            4'd10: config_row=32'hff210543;
            default: config_row=32'hffffffff;
        endcase
    end
    wire [3:0] owner=config_row[31:28];
    wire [3:0] neighbor=config_row[27:24];
    wire [23:0] priority_ids=config_row[23:0];
    wire menu=(total==6 && priority_ids[3:0]!=4'd15);
    wire first=taken==0;
    wire [15:0] remaining={10'b0,~taken};
    wire [15:0] clean_id=remaining & ~{6'd0,queued};
    wire watched=observed && owner==4'd2 && active_id[3:0]==4'd2 && lane<25;
    wire in_region=((lane%5)<=2);
    wire evidence_bit=in_region && data_word!=32'h00000000;
    // Do not expose the result to priority selection before the last image lane.
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            word_reg<='1; taken<=0; accumulator<=0; answer<=0;
        end else if(start) begin
            word_reg<=launch_hint[3:0]; taken<=0; accumulator<=0; answer<=0;
        end else begin
            if(claim && taken!=6'd63) taken[claimant[2:0]]<=1'b1;
            if(watched) begin
                accumulator<=accumulator | evidence_bit;
                if(lane==24) answer<=accumulator | evidence_bit;
            end
        end
    end
    reg [3:0] next_id,prep;
    always @* begin
        next_id=4'd15; prep=4'd15;
        for(integer i=5;i>=0;i=i-1) begin
            if(remaining[priority_ids[4*i+:4]]) next_id=priority_ids[4*i+:4];
            if(clean_id[priority_ids[4*i+:4]]) prep=priority_ids[4*i+:4];
        end
        
    end
    assign head=(1'b0 && remaining[neighbor]) ? neighbor : next_id;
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
            if (useful[j] && j>int'(pointer)) useful_pick = j[W-1:0];
    end
    // Pending tickets are persistent. Prepare the head exactly once before wake.
    wire [15:0] admitted = {6'd0,queued};
    wire prepare = permitted[preferred] && !admitted[preferred];
    assign selected = !menu ? rr_pick : first ? eager :
                      (token_v && permitted[token[3:0]]) ? token :
                      prepare ? {{(W-4){1'b0}},preferred} : useful_pick;
endmodule

