// The scanner consumes one FP32 word of the 5 x 15 strip per tick.
// Use one registered activity query per tick, then register and transfer.
// The controller receives only the byte sampled at CTA start.
module strip_encoder(
    input logic clk,rst_n,valid,static_mode,
    input logic [31:0] pixel,
    output logic [7:0] query_count,
    output logic [5:0] activity,
    output logic [7:0] launch_word,
    output logic finished
);
    logic [3:0] col;
    logic [6:0] seen;
    logic [5:0] node;
    logic [5:0] go_zero,go_one;
    logic [2:0] test;
    logic [1:0] phase;
    always_comb begin
        go_zero=63;go_one=63;test=0;
        case(node)
            6'd0: begin test=4;go_zero=1;go_one=7;end
            6'd1: begin test=5;go_zero=2;go_one=4;end
            6'd2: begin test=0;go_zero=32;go_one=3;end
            6'd3: begin test=2;go_zero=37;go_one=38;end
            6'd4: begin test=1;go_zero=5;go_one=6;end
            6'd5: begin test=2;go_zero=36;go_one=39;end
            6'd6: begin test=0;go_zero=39;go_one=37;end
            6'd7: begin test=3;go_zero=8;go_one=9;end
            6'd8: begin test=0;go_zero=35;go_one=36;end
            6'd9: begin test=2;go_zero=10;go_one=11;end
            6'd10: begin test=5;go_zero=34;go_one=33;end
            6'd11: begin test=5;go_zero=32;go_one=35;end
            6'd16: begin test=2;go_zero=17;go_one=21;end
            6'd17: begin test=3;go_zero=18;go_one=20;end
            6'd18: begin test=4;go_zero=19;go_one=40;end
            6'd19: begin test=5;go_zero=32;go_one=37;end
            6'd20: begin test=5;go_zero=35;go_one=42;end
            6'd21: begin test=0;go_zero=22;go_one=27;end
            6'd22: begin test=1;go_zero=23;go_one=24;end
            6'd23: begin test=4;go_zero=39;go_one=36;end
            6'd24: begin test=4;go_zero=25;go_one=26;end
            6'd25: begin test=5;go_zero=33;go_one=38;end
            6'd26: begin test=3;go_zero=41;go_one=33;end
            6'd27: begin test=5;go_zero=28;go_one=29;end
            6'd28: begin test=1;go_zero=34;go_one=32;end
            6'd29: begin test=3;go_zero=37;go_one=30;end
            6'd30: begin test=4;go_zero=39;go_one=34;end
            default: begin end
        endcase
    end
    wire [5:0] nxt=activity[test] ? go_one : go_zero;
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            phase<=0;col<=0;seen<=0;node<=0;activity<=0;
            launch_word<=255;query_count<=0;finished<=0;
        end else if(phase==0 && valid) begin
            for(int j=0;j<6;j++)
                if(col>=2*j && col<2*j+5 && pixel!=0) activity[j]<=1;
            col<=col==14 ? 0 : col+1'b1;
            seen<=seen+1'b1;
            if(seen==74) begin phase<=1; node<=static_mode ? 6'd16 : 6'd0; end
        end else if(phase==1) begin
            if(test>=6 || nxt==63) $fatal(1,"invalid activity query");
            node<=nxt;query_count<=query_count+1'b1;
            if(nxt[5]) phase<=2;
        end else if(phase==2) begin
            launch_word<={4'd0,node[3:0]};phase<=3;
        end else if(phase==3) begin
            finished<=1;
        end
    end
endmodule
