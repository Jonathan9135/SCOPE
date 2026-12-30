# e8_flow.tcl -- ONE integrated arm, run by e8_integrated.py as: openroad -exit e8_flow.tcl
#   native            OpenROAD's own global_placement (its CPU initial placement and Nesterov)
#   ip-cpu, ip-cuda   the same command, with the initial placement solve of inproc_ip (GPL_IP_SOLVER=cpu|gpu)
#   ext-cpu, ext-cuda, ext-cuda@OPT export -> e8gp -> import; OpenROAD does everything before and after
# then for every arm: positions, detailed_placement, check_placement. Any error ends the arm with a non-zero exit.
# E8_ODB_TCL is the absolute path of e8_odb.tcl, given by the driver. `info script` is not used: under `openroad -exit FILE`
# (b16bda7) it does not name this file, and the working directory is the directory of the arm.
# env: E8_ODB_TCL E8_ARM E8_DESIGN (.odb, or .def with E8_LEF) E8_OUT E8_DENSITY E8_OVERFLOW E8_SEED E8_GP (program) E8_GP_ARM E8_GP_OPT (--gpu-opt, may be empty) E8_THREADS
foreach v {E8_ODB_TCL E8_ARM E8_DESIGN E8_OUT E8_DENSITY E8_OVERFLOW E8_SEED} {
  if {![info exists ::env($v)] || $::env($v) eq ""} { error "e8_flow: $v is not set" }
}
set helper $::env(E8_ODB_TCL)
if {[file pathtype $helper] ne "absolute" || ![file isfile $helper] || ![file readable $helper]} {
  error "e8_flow: E8_ODB_TCL must be the absolute path of a readable e8_odb.tcl, got '$helper'"
}
source $helper
foreach p {e8_movable e8_names e8_export e8_write_pl e8_import e8_odb_complete} {
  if {[llength [info procs $p]] != 1} { error "e8_flow: $helper is incomplete: no proc $p" }
}
set arm $::env(E8_ARM)
set out $::env(E8_OUT)
set ms {}
proc e8_time {name body} {
  global ms
  set t [clock microseconds]
  uplevel #0 $body
  lappend ms "\"$name\": [expr {([clock microseconds] - $t) / 1000.0}]"
}
set design $::env(E8_DESIGN)
e8_time load {
  if {[file extension $design] eq ".odb"} {
    read_db $design
  } else {
    foreach l $::env(E8_LEF) { read_lef $l }
    read_def $design
  }
}
# the matched problem, written by every arm: the driver requires byte-identical files
e8_time export { puts "E8 export: [e8_export $out/problem.e8n $::env(E8_DENSITY)]" }
switch -glob -- $arm {
  native - ip-cpu - ip-cuda {
    e8_time global_placement { global_placement -density $::env(E8_DENSITY) -overflow $::env(E8_OVERFLOW) }
  }
  ext-cpu - ext-cuda - ext-cuda@* {
    set extra {}
    if {[info exists ::env(E8_GP_OPT)] && $::env(E8_GP_OPT) ne ""} { set extra [list --gpu-opt $::env(E8_GP_OPT)] }
    e8_time global_placement {
      exec $::env(E8_GP) --arm $::env(E8_GP_ARM) --in $out/problem.e8n --out $out --seed $::env(E8_SEED) \
        --overflow $::env(E8_OVERFLOW) --threads $::env(E8_THREADS) --no-legal {*}$extra >@ stdout 2>@ stdout
    }
    e8_time import { puts "E8 import: [e8_import $out/global.e8pl] instances" }
  }
  default { error "e8_flow: unknown arm $arm" }
}
e8_time dump { e8_write_pl $out/placed_global.e8pl }
e8_time detailed_placement { detailed_placement }
set legal true
if {[catch { check_placement -verbose } msg]} { set legal false; puts "E8 check_placement: $msg" }
e8_write_pl $out/placed_legal.e8pl
set f [open $out/flow.json w]
puts $f "{\"arm\": \"$arm\", \"check_placement\": $legal, \"ms\": {[join $ms {, }]}}"
close $f
puts "E8_FLOW_DONE $arm"
