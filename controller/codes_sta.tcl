read_liberty $::env(lib)
read_verilog net.v
link_design slice
set T $::env(period)
create_clock -name clk -period $T [get_ports clk]
set pins [get_ports {start take claim launch_hint* runtime_n* ready* owner* pending* queued* token* busy active_id* kind* received datum* claimant* lane*}]
puts "DATA_PINS [llength $pins] INPUT_PINS [llength [all_inputs]] OUTPUT_PINS [llength [all_outputs]]"
if {[llength $pins]+2 != [llength [all_inputs]]} {error "missing primary input"} 
set_input_delay -clock clk -max [expr {$T/5.0}] $pins
set_input_delay -clock clk -min 0 $pins
set_output_delay -clock clk -max [expr {$T/5.0}] [all_outputs]
set_output_delay -clock clk -min 0 [all_outputs]
set_input_transition 0.1 $pins
set_load 0.02 [all_outputs]
set_input_delay -clock clk 0 [get_ports rst_n]
set_false_path -from [get_ports rst_n]
check_setup -verbose
report_checks -path_delay max -digits 5 -fields {slew cap fanout}
report_checks -path_delay min -digits 5 -fields {slew cap fanout}
report_worst_slack -max -digits 5
report_worst_slack -min -digits 5
report_tns -digits 5
report_checks -path_delay max -from $pins -to [all_outputs] -digits 5 -fields {slew cap fanout}
report_checks -path_delay max -from [all_registers -clock clk -clock_pins] -digits 5 -fields {slew cap fanout}
puts "COMPLETE $T"
