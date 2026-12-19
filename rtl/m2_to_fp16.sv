// M1 linear readout, using the port names expected by the external mac_engine.
// State is authoritative: a finite Q16.16 result can round to +/-32768.
module m2_to_fp16 (
    input logic signed [31:0] acc,
    input logic [1:0] st,
    output logic [15:0] y
);
    logic [31:0] magnitude, significand;
    logic [14:0] bits;
    integer top, shift;
    always_comb begin
        magnitude = acc[31] ? -$unsigned(acc) : $unsigned(acc);
        top = 0;
        for (integer i = 0; i < 32; i++)
            if (magnitude[i]) top = i;

        // Round the full significand, including its hidden bit, ties away
        // from zero. Addition to the exponent propagates a rounding carry.
        shift = top - 10;
        if (shift > 0)
            significand = (magnitude >> shift) + ((magnitude >> (shift-1)) & 1);
        else
            significand = magnitude << (-shift);
        if (top < 2)
            bits = {5'b0, magnitude[1:0], 8'b0};
        else
            bits = 15'(((top-2) << 10) + significand);
        case (st)
            2'd0: y = {acc[31], bits};
            2'd1: y = 16'h7c00;
            2'd2: y = 16'hfc00;
            default: y = 16'h0000;
        endcase
    end
endmodule
