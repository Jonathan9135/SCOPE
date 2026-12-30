# e8_odb.tcl -- exchange between an OpenROAD database and the E8 files (run inside openroad).
#   e8_export FILE DENSITY     matched netlist: core, first row's site, instances, signal nets with pin offsets as gpl
#                              takes them (master pin box centre for movable cells, placed position otherwise)
#   e8_write_pl FILE           lower-left corners of the movable instances, in export order (E8PL)
#   e8_import FILE             set those positions and status PLACED; the file must hold every movable instance once
# Instances gpl would not place (status fixed, or a master that is neither core nor block) are exported as fixed when
# they are placed and skipped otherwise. Movable cells are exported in orientation R0, as gpl does.
# Instances are identified by name: the Tcl dbInst of OpenROAD b16bda7 has no getId. e8_names checks that every name is
# unique and can be written to the files; a pin whose instance is not in that index is an error, not a skipped pin.

proc e8_movable {inst} {
  if {[$inst isFixed]} { return 0 }
  return [[$inst getMaster] isCoreAutoPlaceable]
}

# fills the array `state` of the caller: name -> "" for every instance of the block
proc e8_names {block state} {
  upvar 1 $state st
  foreach inst [$block getInsts] {
    set name [$inst getName]
    if {$name eq "" || [regexp {\s} $name]} { error "e8_odb: instance name '$name' is empty or contains white space" }
    if {[info exists st($name)]} { error "e8_odb: duplicate instance name '$name'" }
    set st($name) ""
  }
}

proc e8_export {file density} {
  set block [ord::get_db_block]
  set core [$block getCoreArea]
  set rows [$block getRows]
  if {[llength $rows] == 0} { error "e8_export: the design has no rows" }
  set site [[lindex $rows 0] getSite]
  # state(name): "" = not exported, otherwise {index movable}
  array set state {}
  e8_names $block state
  set f [open $file w]
  puts $f "E8N 1"
  puts $f "core [$core xMin] [$core yMin] [$core xMax] [$core yMax]"
  puts $f "row [$site getWidth] [$site getHeight]"
  puts $f "density $density"
  set lines {}
  set n 0
  foreach inst [$block getInsts] {
    set m [$inst getMaster]
    set mv [e8_movable $inst]
    if {!$mv && ![$inst isPlaced]} { continue }
    set name [$inst getName]
    if {![info exists state($name)] || $state($name) ne ""} { close $f; error "e8_export: instance name '$name' is not unique" }
    set state($name) [list $n $mv]
    if {$mv} {
      lappend lines "[$m getWidth] [$m getHeight] 0 0 0 $name"
    } else {
      set b [$inst getBBox]
      lappend lines "[expr {[$b xMax] - [$b xMin]}] [expr {[$b yMax] - [$b yMin]}] 1 [$b xMin] [$b yMin] $name"
    }
    incr n
  }
  puts $f "insts $n"
  foreach l $lines { puts $f $l }
  set nets {}
  set skipped 0
  foreach net [$block getNets] {
    if {[$net getSigType] in {POWER GROUND} || [$net isSpecial]} { continue }
    set pins {}
    foreach it [$net getITerms] {
      set inst [$it getInst]
      set name [$inst getName]
      if {![info exists state($name)]} { close $f; error "e8_export: net [$net getName] has a pin on unknown instance '$name'" }
      if {$state($name) eq ""} { incr skipped; continue }
      lassign $state($name) i mv
      if {$mv} {
        set m [$inst getMaster]
        set b [[$it getMTerm] getBBox]
        lappend pins "$i [expr {([$b xMin] + [$b xMax]) / 2 - [$m getWidth] / 2}] [expr {([$b yMin] + [$b yMax]) / 2 - [$m getHeight] / 2}]"
      } else {
        lassign [$it getAvgXY] ok x y
        if {!$ok} { incr skipped; continue }
        lappend pins "-1 [expr {int($x)}] [expr {int($y)}]"
      }
    }
    foreach bt [$net getBTerms] {
      lassign [$bt getFirstPinLocation] ok x y
      if {!$ok} { incr skipped; continue }
      lappend pins "-1 $x $y"
    }
    lappend nets [list [$net getName] $pins]
  }
  puts $f "nets [llength $nets]"
  foreach e $nets {
    lassign $e name pins
    puts $f "[llength $pins] $name"
    foreach p $pins { puts $f $p }
  }
  close $f
  return "insts $n nets [llength $nets] skipped_pins $skipped"
}

proc e8_write_pl {file} {
  set lines {}
  foreach inst [[ord::get_db_block] getInsts] {
    if {![e8_movable $inst]} { continue }
    set b [$inst getBBox]
    lappend lines "[$b xMin] [$b yMin] [$inst getName]"
  }
  set f [open $file w]
  puts $f "E8PL 1\n[llength $lines]"
  foreach l $lines { puts $f $l }
  close $f
}

# Places every movable instance exactly as the file says. The whole file is checked before the first instance is moved:
# each movable instance of the block must be there exactly once, with integer positions, and nothing else.
proc e8_import {file} {
  set block [ord::get_db_block]
  array set state {}
  e8_names $block state
  set want 0
  foreach inst [$block getInsts] { if {[e8_movable $inst]} { incr want } }
  set f [open $file r]
  set lines [split [read $f] "\n"]
  close $f
  if {[lindex $lines 0] ne "E8PL 1"} { error "e8_import: $file is not an E8PL file" }
  if {[lindex $lines end] ne ""} { error "e8_import: $file is truncated: the last line has no end" }
  set n [lindex $lines 1]
  if {![string is integer -strict $n] || $n < 0} { error "e8_import: bad instance count '$n' in $file" }
  if {[llength $lines] - 3 < $n} { error "e8_import: $file is truncated: [expr {[llength $lines] - 3}] of $n instances" }
  if {[llength $lines] - 3 > $n} { error "e8_import: $file has more lines than its $n instances" }
  if {$n != $want} { error "e8_import: incomplete import: $file has $n instances, the block has $want movable ones" }
  set todo {}
  foreach line [lrange $lines 2 end-1] {
    # split, not a list: names may contain backslashes, as in reg\[0\]
    set w [split $line " "]
    if {[llength $w] != 3} { error "e8_import: bad line '$line'" }
    lassign $w x y name
    if {![string is wideinteger -strict $x] || ![string is wideinteger -strict $y]} { error "e8_import: bad position in line '$line'" }
    if {![info exists state($name)]} { error "e8_import: no instance $name" }
    if {$state($name) ne ""} { error "e8_import: $name appears twice" }
    set state($name) done
    set inst [$block findInst $name]
    if {$inst eq "NULL" || $inst eq ""} { error "e8_import: no instance $name" }
    if {![e8_movable $inst]} { error "e8_import: $name is not movable" }
    lappend todo $inst $x $y
  }
  foreach {inst x y} $todo {
    $inst setOrient R0
    $inst setLocation $x $y
    $inst setPlacementStatus PLACED
  }
  return $n
}

# last definition of this file: e8_flow.tcl checks it, so a cut-off copy is noticed
proc e8_odb_complete {} { return 1 }
